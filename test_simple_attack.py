from unittest import TestCase
from simple_attack import choose,penalty_spot

class Rules(TestCase):
    def pick(self,**extras):
        return choose(**dict(dict(ball=True,mates=(),rivals=(),exits=((100,0),(32,51),(33,-52))),**extras))
    def test_furthest_safe_visible_receiver(self):
        self.assertEqual(self.pick(mates=((150,70),(250,-65),(120,0))).vector,(250,-65))
        self.assertEqual(self.pick(mates=((150,70),(250,-65)),rivals=((245,-71),)).vector,(150,70))
    def test_no_backpass(self):
        self.assertEqual(self.pick(mates=((-100,0),)).kind,'carry')
    def test_wait_for_contact_then_move_away(self):
        p=dict(rivals=((52,-12),),previous=((71,-12),),dt=.13)
        result=self.pick(**p)
        self.assertEqual(result.kind,'feint')
        self.assertGreater(result.vector[1],0)
        self.assertNotEqual(self.pick(**dict(p,previous=((49,-12),))).kind,'feint')
    def test_shoot_only_at_verified_spot_with_control(self):
        self.assertEqual(self.pick(spot=(12,5)).kind,'shoot')
        self.assertNotEqual(self.pick(spot=(50,5)).kind,'shoot')
        self.assertEqual(self.pick(spot=(12,5),ball=False).kind,'hold')
    def test_penalty_mark_geometry(self):
        x,y=penalty_spot((0,0),(0,90),(90,0),(90,90))
        self.assertAlmostEqual(x,30,places=4);self.assertAlmostEqual(y,45)


    def test_camera_recovers_penalty_spot_from_perspective_box(self):
        import cv2
        import numpy as np
        from simple_attack import find_spot, penalty_spot
        frame=np.full((472,1024,3),(60,123,43),dtype=np.uint8)
        box=((590,85),(730,307),(806,85),(965,307))
        for a,b in ((0,1),(0,2),(1,3),(2,3)):
            cv2.line(frame,box[a],box[b],(222,232,210),3)
        carrier=penalty_spot(*box)
        pos=find_spot(frame,carrier)
        self.assertIsNotNone(pos)
        self.assertLess(abs(pos[0])+abs(pos[1]),12)
        self.assertEqual(self.pick(spot=pos).kind,'shoot')
        frame[:]=(60,123,43)
        self.assertIsNone(find_spot(frame,carrier))

    def test_led_panel_blue_does_not_look_like_selected_player(self):
        from unittest.mock import patch
        import numpy as np
        from match_simple_ai import visible_markers
        f=np.full((1080,2340,3),(68,123,53), dtype=np.uint8)
        f[440:470,1043:1060]=(170,30,60)
        with patch('match_simple_ai.selection_cursors',return_value=((400,170),(1050,415),(1420,310))):
            self.assertEqual(visible_markers(f),((1050,415),))

    def test_furthest_outlet_is_not_sent_with_a_defender_on_the_kick(self):
        self.assertEqual(self.pick(mates=((120,-95),),rivals=((37,9),)).kind,'carry')
        self.assertEqual(self.pick(mates=((120,-95),),rivals=((49,9),)).kind,'pass')

    def test_camera_carry_uses_short_gesture_in_both_halves(self):
        from math import hypot
        from unittest.mock import Mock, patch
        from match_simple_ai import choose_ai, gesture
        from simple_attack import Attack

        origin=(125,75)
        state=Mock(carrier=origin)
        for right in (True,False):
            with patch('match_simple_ai.visible_plan',return_value=Attack('carry',(130,40))):
                play=choose_ai(state,right)
            self.assertEqual(play.kind,'solo carry')
            dx,dy=play.target[0]-origin[0],play.target[1]-origin[1]
            self.assertLessEqual(hypot(dx,dy),11)
            self.assertGreater(dx if right else -dx,0)
            self.assertAlmostEqual(dy/abs(dx),40*1.18/130)
            probe=Mock()
            gesture(probe,play,origin)
            self.assertEqual(sum(probe.send_touch.call_args.args[-2:]),194)

    def test_camera_pass_keeps_normal_input_and_receiver(self):
        from unittest.mock import Mock, patch
        from match_simple_ai import choose_ai, gesture
        from simple_attack import Attack

        origin=(125,75)
        with patch('match_simple_ai.visible_plan',return_value=Attack('pass',(130,40))):
            play=choose_ai(Mock(carrier=origin))
        self.assertEqual(play.kind,'pass')
        self.assertEqual(play.receiver,play.target)
        probe=Mock()
        gesture(probe,play,origin)
        self.assertEqual(sum(probe.send_touch.call_args.args[-2:]),130)

    def test_optional_continuous_carry_updates_same_joystick(self):
        from unittest.mock import Mock, patch
        from match_simple_ai import choose_ai, gesture
        from simple_attack import Attack

        origin=(125,75)
        state=Mock(carrier=origin)
        probe=Mock()
        with patch.dict('os.environ',{'EFOOTBALL_CONTINUOUS_STEER':'1'}):
            for direction in ((130,0),(0,80)):
                with patch('match_simple_ai.visible_plan',return_value=Attack('carry',direction)):
                    play=choose_ai(state)
                self.assertEqual(play.kind,'steer')
                gesture(probe,play,origin)
        self.assertEqual([c.args for c in probe.send_touch.call_args_list],
                         [('steer',604,690),('steer',470,824)])

    def test_unreadable_camera_invalidates_cached_carry(self):
        from unittest.mock import patch
        import match_simple_ai as ai
        from simple_attack import Attack

        with patch.multiple(ai,camera_frame=object(),frame_time=10.2,last_read=10.0,
                            last_scene=(1,Attack('carry',(130,40)))), \
             patch.object(ai,'monotonic',return_value=10.24), \
             patch.object(ai,'visible_markers',return_value=()) as scan:
            self.assertEqual(ai.visible_plan(True).kind,'hold')
            with patch.object(ai,'frame_time',10.23):
                self.assertEqual(ai.visible_plan(True).kind,'hold')
            self.assertEqual(scan.call_count,2)

    def test_bridge_waits_if_ball_or_same_carrier_is_not_visible(self):
        from unittest.mock import patch
        import numpy as np
        import match_simple_ai as ai
        from simple_attack import Attack
        from phone import steering_anchor_valid
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        frame[64:72,2085:2100]=240
        old=((1100,500),)
        with patch.object(ai,'match_scoreboard_visible',return_value=True), \
             patch.object(ai,'pitch_players',return_value=((),(),((100,0),),(1100,500))), \
             patch.object(ai,'choose',return_value=Attack('carry',(100,0))), \
             patch.object(ai,'read_touch',return_value=None):
            for current,ball,expected in [(((1104,500),),True,True),
                                         (((1104,500),),False,False),
                                         (((1155,500),),True,False),
                                         ((),True,False)]:
                with patch.object(ai,'visible_markers',side_effect=(old,current)), \
                     patch.object(ai,'ball_visible_at_feet',return_value=ball):
                    result=ai.bridge_camera_steer(frame,frame,(100,70),True)
                self.assertEqual(result is not None,expected)
                if result:
                    self.assertEqual((result.kind,result.target),('steer',(110,70)))
        self.assertTrue(steering_anchor_valid(1.0,1.54,'unknown'))
        self.assertFalse(steering_anchor_valid(1.0,1.56,'unknown'))
        self.assertFalse(steering_anchor_valid(1.0,1.10,'opponent'))
        self.assertFalse(steering_anchor_valid(1.0,1.10,'loose'))

    def test_opt_in_feint_swipes_toward_closing_defender(self):
        from unittest.mock import Mock,patch
        import numpy as np
        import match_simple_ai as ai
        from simple_attack import Attack
        state=Mock(carrier=(120,70))
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        for right in (True,False):
            sign=1 if right else -1
            cursor=(1100,500)
            previous_cursor=cursor if right else (1239,500)
            with patch.dict('os.environ',{'EFOOTBALL_FEINT_TOWARD_PRESS':'1'}), \
                 patch.multiple(ai,camera_frame=frame,frame_time=10.2,last_read=10.,last_scene=None,
                    history=None,press_history=(sign,10.05,((74.,12.),),previous_cursor),last_feint=0,spot_count=0), \
                 patch.object(ai,'monotonic',return_value=10.22), \
                 patch.object(ai,'visible_markers',return_value=(cursor,)), \
                 patch.object(ai,'ball_visible_at_feet',return_value=True), \
                 patch.object(ai,'pitch_players',return_value=((),(),((100,0),),(400,230))), \
                 patch.object(ai,'local_press',return_value=((70,17),)), \
                 patch.object(ai,'find_spot',return_value=None):
                play=ai.choose_ai(state,right)
                self.assertEqual(play.kind,'feint')
                self.assertGreater(sign*(play.target[0]-120),0)
                self.assertGreater(play.target[1],70)
                probe=Mock()
                ai.gesture(probe,play,(120,70))
                command,x,y,end_x,end_y,travel,hold=probe.send_touch.call_args.args
                self.assertEqual((command,x,y,travel,hold),('feint',470,690,105,0))
                self.assertGreater(sign*(end_x-x),0)
                self.assertGreater(end_y,y)

    def test_optional_held_feint_sends_overlap_then_steers(self):
        from unittest.mock import Mock,patch
        import match_simple_ai as ai
        from simple_attack import Attack
        origin=(120,70)
        radar=Mock(carrier=origin)
        probe=Mock()
        with patch.dict('os.environ',{'EFOOTBALL_CONTINUOUS_STEER':'1','EFOOTBALL_HELD_FEINT':'1'}),patch.object(ai,'last_feint',0):
            with patch.object(ai,'visible_plan',return_value=Attack('feint',(60,0))):
                move=ai.choose_ai(radar,False)
            self.assertEqual(move.kind,'held feint')
            ai.gesture(probe,move,origin)
            with patch.object(ai,'visible_plan',return_value=Attack('carry',(80,40))):
                ai.gesture(probe,ai.choose_ai(radar,False),origin)
        self.assertEqual(probe.send_touch.call_args_list[0].args,('steer_press',336,690))
        self.assertEqual(probe.send_touch.call_args_list[1].args[0],'steer')

    def test_pressure_reset_stays_visible_aligned_and_clear(self):
        from dataclasses import replace
        from unittest.mock import patch
        import match_simple_ai as ai
        from tactics import Radar
        origin,target=(110,70),(110,90)
        state=Radar(carrier=origin,heading=(0,1),teammates=(target,),
                    opponents=((126,68),(150,95),(167,50),(170,85),(180,112)))
        with patch.object(ai,'visible_markers',return_value=((500,400),)), \
             patch.object(ai,'ball_visible_at_feet',return_value=True), \
             patch.object(ai,'pitch_players',return_value=(((0,92),),(),(),(500,410))):
            self.assertEqual(ai.pressure_reset(state,object(),True).receiver,target)
            self.assertIsNone(ai.pressure_reset(replace(state,heading=(1,0)),object(),True))
            self.assertEqual(ai.pressure_reset(replace(state,heading=None),object(),True,allow_turn=True).kind,'turn')
            tight=replace(state,heading=None,opponents=((123,68),*state.opponents[1:]))
            self.assertIsNone(ai.pressure_reset(tight,object(),True,allow_turn=True))
            self.assertIsNone(ai.pressure_reset(state,object(),True,(target,)))
            self.assertIsNone(ai.pressure_reset(replace(state,opponents=state.opponents+((110,83),)),object(),True))

    def test_repeat_sideways_carry_waits_for_forward_progress(self):
        from unittest.mock import Mock,patch
        import match_simple_ai as ai
        from simple_attack import Attack
        origin=(125,75)
        state=Mock(carrier=origin)
        probe=Mock()
        with patch.dict('os.environ',{'EFOOTBALL_PROGRESSIVE_CARRY':'1','EFOOTBALL_PRESSURE_RESET':'0'}), \
             patch.object(ai,'lateral_origin',None), \
             patch.object(ai,'visible_plan',return_value=Attack('carry',(8,80))):
            first=ai.choose_ai(state,True)
            self.assertIsNotNone(first)
            ai.gesture(probe,first,origin)
            self.assertIsNone(ai.choose_ai(state,True))
            self.assertIsNotNone(ai.choose_ai(Mock(carrier=(132,75)),True))

    def test_tutorial_feints_use_direction_of_stride_not_direction_of_defender(self):
        from match_simple_ai import tutorial_feint
        def pick(stride,press):
            return tutorial_feint(stride,press,((80,55),(80,-55)),(press,))
        head_on=pick((20,0),(58,5))
        self.assertEqual((head_on.kind,head_on.vector),('solo double touch',(60,0)))
        angle=pick((20,0),(49,43))
        self.assertEqual((angle.kind,angle.vector),('solo marseille turn',(0,-55)))
        self.assertIsNone(pick(None,(58,5)))
        self.assertIsNone(pick((0,20),(58,5)))

    def test_sustained_press_merges_duplicate_shirts_but_requires_approach(self):
        from match_simple_ai import continuous_press
        prior=((84,12),(85,16),(185,80))
        current=((69,11),(72,15),(170,80))
        self.assertEqual(continuous_press(prior,current,.30),(69,11))
        self.assertIsNone(continuous_press(prior,current,.54))
        self.assertIsNone(continuous_press(current,prior,.30))
        self.assertIsNone(continuous_press(((74,34),(74,6)),((61,20),),.30))
