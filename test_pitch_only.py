import unittest
from unittest.mock import patch
import numpy as np

from pitch_only import CameraCoach, best_outlet, pitch_pixels


class CameraOnly(unittest.TestCase):
    def test_hidden_hud_changes_cannot_change_a_pitch_decision(self):
        f=np.zeros((1080,2340,3),np.uint8)
        other=f.copy();other[855:]=255
        self.assertTrue(np.array_equal(pitch_pixels(f),pitch_pixels(other)))
        with patch('tactics.read_radar',side_effect=AssertionError('legacy reader called')):
            self.assertIsNone(CameraCoach().decide(f,0))
            self.assertIsNone(CameraCoach().decide(other,0))

    def test_declines_a_blocked_pass_and_accepts_a_visible_angle(self):
        self.assertIsNone(best_outlet(((90,0),),((45,0),),(1,0),True))
        self.assertEqual(best_outlet(((95,0),(72,67)),((45,0),),(1,0),True),(72,67))
        self.assertIsNone(best_outlet(((-75,22),),(),(1,0),True))

    def test_pressure_pass_compares_longer_visible_outlet(self):
        self.assertEqual(best_outlet(((84,70),(345,-12)),((60,43),),(1,0),True),(345,-12))

    def test_pressure_pass_rejects_defender_who_can_step_into_lane(self):
        self.assertIsNone(best_outlet(((340,0),),((260,38),),(1,0),True))
        self.assertEqual(best_outlet(((340,0),),((260,38),),(1,0),False),(340,0))

    def test_recut_requires_a_unique_defender_actually_following(self):
        from pitch_only import recut_route
        ways=((100,-52),(100,52))
        def route(rivals,motion=(0,20),extra=()):
            return recut_route((42,0),rivals,motion,1,ways,(*rivals,*extra))
        result=route(((39,8),))
        self.assertLess(result[0][1],0)
        self.assertGreater(result[1][0],0)
        self.assertIsNone(route(((42,-20),)))
        self.assertIsNone(route(((39,8),(43,9))))
        self.assertIsNone(route(((39,8),),extra=((16,-40),)))
        self.assertIsNone(route(((39,8),),motion=None))

    def test_post_skill_sprint_needs_fresh_touch_and_clear_exit(self):
        from pitch_view import Touch
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        def decide(touch, rivals):
            coach=CameraCoach()
            coach.escape=(1.,(100.,0.))
            coach.reference_exit_at=1.
            coach.burst_origin=(frame,cursor,(36,0))
            with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',return_value=False), patch('pitch_only.visible_markers',return_value=(cursor,)), patch('pitch_only.central_restart',return_value=False), patch('pitch_only.read_touch',return_value=touch), patch('pitch_only.local_press',return_value=()), patch('pitch_only.pitch_players',return_value=((),rivals,(),(0,0))), patch('pitch_only.find_spot',return_value=None), patch('pitch_only.pitch_line_motion',return_value=(74,0)):
                return coach.decide(frame,1.1)
        touch=Touch(cursor,(1000,590))
        self.assertEqual(decide(touch,((-38,0),)).kind,'solo sprint')
        for result in (decide(touch,((55,0),)),decide(None,((-38,0),)),decide(touch,())):
            self.assertNotEqual(getattr(result,'kind',None),'solo sprint')

    def test_short_restart_checks_real_grass_before_untracked_outlet(self):
        from pitch_only import restart_corridor_clear,visible_pass_lanes
        z=np.empty((1080,2340,3),np.uint8);z[:]=(43,110,43)
        self.assertTrue(restart_corridor_clear(z,(600,500),(115,-55),'yellow'))
        z[403:445,699:742]=(207,181,41)
        self.assertFalse(restart_corridor_clear(z,(600,500),(115,-55),'yellow'))
        self.assertEqual(visible_pass_lanes(((95,56),),()),(((95,56),False),))
        self.assertEqual(visible_pass_lanes(((95,56),),((54,31),)),(((95,56),False),))
        self.assertEqual(visible_pass_lanes(((95,56),),((120,-80),)),(((95,56),True),))

    def test_midrange_uses_the_close_camera_ball_geometry(self):
        from pitch_only import midrange_ball,midrange_possession
        import cv2
        f=np.empty((1080,2340,3),np.uint8);f[:]=(45,122,45)
        marker=(890,428)
        cv2.circle(f,(898,527),5,(244,244,244),-1)  # small shirt highlight
        cv2.circle(f,(1008,671),11,(244,244,244),-1)
        rivals=((76.5,42.9),)
        ball=midrange_ball(f,marker)
        self.assertIsNotNone(ball)
        self.assertEqual(midrange_possession(ball,marker,(),rivals),'rival')
        self.assertEqual(midrange_possession(None,marker,(),rivals),'unknown')
        self.assertEqual(midrange_possession((908,572),marker,(),rivals),'own')
        self.assertEqual(midrange_possession((1004,581),marker,(),((-170,0),)),'own')
        self.assertNotEqual(midrange_possession((1004,581),marker,(),((55,28),)),'own')
        self.assertNotEqual(midrange_possession((1004,581),marker,(),()),'own')

    def test_midrange_control_rejects_a_one_frame_highlight_or_selection_change(self):
        from pitch_only import consecutive_control
        a=(1.,(800,400),(812,542))
        self.assertFalse(consecutive_control(None,1.1,(820,402),(829,545)))
        self.assertTrue(consecutive_control(a,1.1,(820,402),(829,545)))
        self.assertFalse(consecutive_control(a,1.1,(990,404),(1000,545)))
        self.assertFalse(consecutive_control(a,1.1,(820,402),(859,610)))
        self.assertFalse(consecutive_control(a,1.45,(820,402),(829,545)))

    def test_midrange_changes_lane_before_a_front_defender_closes(self):
        from pitch_only import midrange_diagonal
        ways=((110,0),(100,38),(100,-38),(80,-65))
        self.assertEqual(midrange_diagonal(ways,((119,48),)),(100,-38))
        self.assertIsNone(midrange_diagonal(ways,((119,48),(48,-35))))
        self.assertIsNone(midrange_diagonal(ways,((180,70),)))

    def test_open_sprint_needs_control_and_a_clear_runway(self):
        from pitch_only import open_sprint_lane
        ways=((110,0),(105,38))
        self.assertEqual(open_sprint_lane(ways,((160,92),),(8,0),(1,0)),(110,0))
        self.assertIsNone(open_sprint_lane(ways,((47,-40),),(8,0)))
        self.assertIsNone(open_sprint_lane(ways,((138,0),),(8,0)))
        self.assertIsNone(open_sprint_lane(ways,((160,92),),(19,0)))
        self.assertIsNone(open_sprint_lane(ways,((160,92),),(8,0),(-1,0)))
        self.assertIsNone(open_sprint_lane(ways,(),(8,0)))

    def test_matchup_route_predicts_the_defender_and_checks_cover(self):
        from pitch_only import matchup_escape
        ways=((105,0),(80,-65),(80,65))
        self.assertEqual(matchup_escape(ways,((72,9),),((70,7),),(16,0),.25),(80,-65))
        self.assertIsNone(matchup_escape(ways,((72,9),(48,-42)),((70,7),(48,-42)),(16,0),.25))
        self.assertIsNone(matchup_escape(ways,((46,9),),((70,7),),(16,0),.25))
        self.assertIsNone(matchup_escape(ways,((72,9),),((70,7),(74,8)),(16,0),.25))

    def test_solo_keeps_a_safe_carry_instead_of_turning_to_a_teammate(self):
        from pitch_view import Touch
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        def decide(solo):
            coach=CameraCoach(solo_carry_first=solo)
            with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',return_value=False), patch('pitch_only.visible_markers',return_value=(cursor,)), patch('pitch_only.central_restart',return_value=False), patch('pitch_only.read_touch',return_value=Touch(cursor,(1000,590))), patch('pitch_only.local_press',return_value=((82,0),)), patch('pitch_only.pitch_players',return_value=(((80,-80),),((58,0),),((75,70),),(0,0))), patch('pitch_only.find_spot',return_value=None), patch('pitch_only.best_outlet',return_value=(80,-80)):
                return coach.decide(frame,1.)
        self.assertEqual(decide(False).kind,'turn')
        solo=decide(True)
        self.assertEqual((solo.kind,solo.vector),('steer',(75,70)))

    def test_solo_carry_keeps_the_exit_instead_of_shooting_at_the_spot(self):
        from pitch_view import Touch
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        def decide(solo):
            coach=CameraCoach(solo_carry_first=solo)
            coach.escape=(1.,(100.,0.))
            with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',return_value=False), patch('pitch_only.visible_markers',return_value=(cursor,)), patch('pitch_only.central_restart',return_value=False), patch('pitch_only.read_touch',return_value=Touch(cursor,(1000,590))), patch('pitch_only.local_press',return_value=()), patch('pitch_only.pitch_players',return_value=((),((-55,0),),(),(0,0))), patch('pitch_only.find_spot',return_value=(20,0)):
                return coach.decide(frame,1.1)
        self.assertEqual(decide(False).kind,'shoot')
        self.assertEqual(decide(True).kind,'steer')

    def test_post_skill_does_not_cancel_the_exit_before_the_touch_finishes(self):
        from pitch_view import Touch
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        coach=CameraCoach()
        coach.escape=(1.,(100.,0.))
        with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',return_value=False), patch('pitch_only.visible_markers',return_value=(cursor,)), patch('pitch_only.central_restart',return_value=False), patch('pitch_only.read_touch',return_value=Touch(cursor,(1000,590))), patch('pitch_only.local_press',return_value=()), patch('pitch_only.pitch_players',return_value=((),((55,0),),(),(0,0))), patch('pitch_only.find_spot',return_value=None):
            self.assertIsNone(coach.decide(frame,.91))
            self.assertEqual(coach.escape,(1.,(100.,0.)))

    def test_follow_through_uses_same_side_only_if_both_segments_are_open(self):
        from pitch_only import after_cut_step
        press=(61,-4)
        ways=((100,65),(100,-65))
        self.assertEqual(after_cut_step(press,ways,(press,),1),(18,49))
        self.assertIsNone(after_cut_step(press,ways,(press,(48,28)),1))

    def test_double_touch_checks_two_separate_lanes(self):
        from pitch_only import double_touch_side
        ways=((105,-52),(105,52))
        step,exit_delta=double_touch_side((42,0),ways,((15,-38),))
        self.assertGreater(step[1],abs(step[0]))
        self.assertGreater(exit_delta[0],0)
        self.assertIsNone(double_touch_side((42,0),ways,((15,-38),(75,49))))
        self.assertIsNone(double_touch_side((42,0),((115,0),),()))

    def test_covering_defender_can_reach_a_gap_that_looks_clear(self):
        from pitch_only import double_touch_side
        primary=(44.1,-6.4)
        step, exit_delta=double_touch_side(primary,((80,65),),(primary,))
        self.assertEqual((step,exit_delta),((18,49),(62,16)))
        cover=(48.2,27.9)
        self.assertIsNone(double_touch_side(primary,((80,65),),(primary,cover)))

    def test_cover_guard_preserves_open_side_and_one_defender_routes(self):
        from pitch_only import double_touch_side
        primary=(42,0)
        ways=((105,-52),(105,52))
        step,_=double_touch_side(primary,ways,(primary,(47,28)))
        self.assertLess(step[1],0)
        self.assertIsNotNone(double_touch_side(primary,ways,(primary,(44,2),(-70,3))))

    def test_restart_touch_opens_away_from_an_approaching_defender(self):
        from pitch_only import reception_route
        ways=((110,0),(40,-62),(40,62),(22,-31),(22,31))
        mates=((95,-94),(-92,-80))
        self.assertLess(reception_route(ways,mates,((170,31),))[1],0)
        self.assertGreater(reception_route(ways,mates,((170,-31),))[1],0)
        self.assertLess(reception_route(ways,mates,((168,-1),(195,29),(199,45)))[1],0)
        self.assertIsNone(reception_route(ways,mates,((218,4),)))
        self.assertIsNone(reception_route(ways,mates,((170,31),(20,-31),(30,-54))))

    def test_reception_obstacles_keep_shirt_detection_over_noisy_labels(self):
        from pitch_only import reception_opponents
        self.assertEqual(reception_opponents(((70,-85),),((71,-80),(0,-42),(146,0)),((86,-83),)),
                         ((146,0),(86,-83)))

    def test_reception_skill_needs_closing_front_defender_and_fresh_ball(self):
        from pitch_only import reception_press
        rival=(66,-16)
        self.assertEqual(reception_press((rival,),((75,-14),),(4,1),.20),rival)
        self.assertIsNone(reception_press((rival,),((67,-16),),(4,1),.20))
        self.assertIsNone(reception_press((rival,),((75,-14),),None,.20))
        self.assertIsNone(reception_press((rival,),((75,-14),),(4,1),.70))
        self.assertIsNone(reception_press(((44,-16),),((55,-14),),(4,1),.20))

    def test_shoulder_cover_only_blocks_when_a_trailing_defender_is_catching_up(self):
        from pitch_only import double_touch_side, shoulder_cover
        body=(-48,31)
        self.assertFalse(shoulder_cover((body,),((-51,31),),.13))
        catching=shoulder_cover((body,),((-61,30),),.13)
        self.assertTrue(catching)
        self.assertIsNone(double_touch_side((58,-4),((100,65),),catching))
        self.assertIsNotNone(double_touch_side((58,-4),((100,-65),),catching))

    def test_open_play_early_cut_requires_a_closing_gap_not_just_proximity(self):
        from pitch_only import advancing_pressure
        body=((73,-1),)
        self.assertEqual(advancing_pressure((),body,((109,6),),(4,2),.156),body[0])
        self.assertEqual(advancing_pressure((),((67,-4),),((84,-6),),(5,1),.20),(67,-4))
        self.assertIsNone(advancing_pressure((),body,((75,0),),(4,2),.156))
        self.assertIsNone(advancing_pressure((),body,((109,6),),None,.156))
        self.assertIsNone(advancing_pressure((),((43,0),),((73,0),),(4,2),.18))

    def test_reception_follows_closing_body_when_shirt_is_briefly_missing(self):
        from pitch_only import reception_body_press
        bodies=((33,-43),(59,-7),(86,21))
        self.assertEqual(reception_body_press((),bodies,((84,1),),(8,4),.19),(59,-7))
        self.assertIsNone(reception_body_press(((89,21),),bodies,((84,1),),(8,4),.19))
        self.assertIsNone(reception_body_press((),bodies,((82,-32),),(8,4),.19))
        self.assertIsNone(reception_body_press((),bodies,((84,1),),None,.19))

    def test_reception_distinguishes_cursor_arrow_from_covering_opponent(self):
        from pitch_only import reception_skill_obstacles
        points=((33,23),(48,28),(66,-16))
        self.assertEqual(reception_skill_obstacles(points,((66,-16),),((75,-14),)),points[1:])
        self.assertEqual(reception_skill_obstacles(points,((66,-16),),((46,27),)),points)
        self.assertEqual(reception_skill_obstacles(points,((33,23),(66,-16)),()),points)

    def test_sprint_requires_same_presser_to_be_behind(self):
        from pitch_only import cleared_press
        self.assertTrue(cleared_press((40,3),((-21,3),),(61,0)))
        self.assertFalse(cleared_press((40,3),((27,3),),(13,0)))
        self.assertFalse(cleared_press((40,3),((-21,3),(-20,4)),(61,0)))
        self.assertFalse(cleared_press((40,3),(),(61,0)))

    def test_wide_free_kick_aims_from_ball_not_the_marked_player(self):
        f=np.zeros((1080,2340,3),dtype=np.uint8)
        kicker=(760,420)
        def decide(ball):
            with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',return_value=True), patch('pitch_only.goal_net_view',return_value=False), patch('pitch_only.goal_keeper_cursor',return_value=None), patch('pitch_only.visible_markers',return_value=(kicker,)), patch('pitch_only.visible_ball',return_value=ball), patch('pitch_only.pitch_players',return_value=(((165,62),),((190,-80),),(),(0,0))):
                return CameraCoach().decide(f,2.)
        self.assertIsNone(decide(None))
        action=decide((860,498))
        self.assertEqual(action.kind,'pass')
        self.assertAlmostEqual(action.vector[0],165-100*1024/2340)

    def test_defensive_touch_ignores_a_white_patch_without_a_player(self):
        from pitch_only import opponent_ball_delta
        with patch('pitch_only.visible_ball',return_value=(570,620)):
            self.assertIsNone(opponent_ball_delta(None,(500,500),(),()))
            self.assertIsNone(opponent_ball_delta(None,(500,500),((30,18),),((38,20),)))
            self.assertEqual(opponent_ball_delta(None,(500,500),(),((30,18),)),(70,30))

    def test_restart_needs_visible_center_paint_and_in_range_cursor(self):
        from pitch_only import central_restart
        im=np.zeros((1080,2340,3),np.uint8)
        im[235:405,1135:1141]=200
        im[675:835,1115:1120]=200
        self.assertTrue(central_restart(im,(1150,447)))
        self.assertFalse(central_restart(im,(850,447)))
        im[675:835]=0
        self.assertFalse(central_restart(im,(1150,447)))

    def test_reacquire_requires_a_unique_red_shirt(self):
        from pitch_only import reacquire_red
        f=np.zeros((1080,2340,3),np.uint8)
        f[538:552,492:506]=(190,22,40)
        self.assertIsNotNone(reacquire_red(f,(500,500)))
        f[539:552,519:531]=(190,22,40)
        self.assertIsNone(reacquire_red(f,(500,500)))

    def test_blue_kit_ignores_a_red_cursor_and_tracks_only_blue_body(self):
        from match_simple_ai import visible_markers
        from pitch_only import reacquire_red
        f=np.full((1080,2340,3),(32,112,43),np.uint8)
        f[540:557,495:505]=(26,60,185)
        f[540:557,895:905]=(192,35,40)
        with patch('match_simple_ai.selection_cursors',return_value=((500,500),(900,500))):
            self.assertEqual(visible_markers(f,kit='blue'),((500,500),))
        self.assertIsNotNone(reacquire_red(f,(500,500),kit='blue'))
        self.assertIsNone(reacquire_red(f,(900,500),kit='blue'))

    def test_through_ball_requires_visible_run_and_clear_onside_look(self):
        from pitch_only import through_outlet
        mates=((135,38),)
        defense=((150,-65),(224,125))
        self.assertEqual(through_outlet(mates,defense,((115,38),),(0,0),.25,(1,0)),(177.4,38.0))
        self.assertIsNone(through_outlet(mates,defense,mates,(0,0),.25,(1,0)))
        self.assertIsNone(through_outlet(mates,defense[:1],((115,38),),(0,0),.25,(1,0)))
        self.assertIsNone(through_outlet(mates,defense+((100,25),),((115,38),),(0,0),.25,(1,0)))

    def test_ownership_will_not_pass_for_the_other_team(self):
        from pitch_only import ownership_evidence
        from pitch_view import Touch
        # In the recorded 12:06 incident the weak feet detector fired while
        # the red player at (31, 18) controlled the ball. This must be ignored.
        self.assertFalse(ownership_evidence(None,True,((31,18),),False))
        self.assertTrue(ownership_evidence(None,True,((70,-3),),False))
        self.assertTrue(ownership_evidence(Touch((1208,451),(1187,538)),False,((70,-3),),False))
        self.assertFalse(ownership_evidence(Touch((1000,420),(1110,518)),False,((46,4),),True))

    def test_waits_for_pass_release_and_yields_on_verified_reception(self):
        from pitch_only import Action
        from pitch_view import Touch
        c=CameraCoach()
        c.lock=(0.,(500,500))
        c.confirm_dispatch(Action('pass',(1,0)),0.)
        self.assertTrue(c.hold_for_release(.8,(526,494),Touch((526,494),(520,580))))
        self.assertTrue(c.hold_for_release(1.3,(530,495),None))
        self.assertFalse(c.hold_for_release(1.4,(860,480),Touch((860,480),(863,558))))
        c.confirm_dispatch(Action('through ball',(2,0)),2.)
        self.assertFalse(c.hold_for_release(3.6,(512,500),None))

    def test_blue_boards_are_not_passing_targets(self):
        from simple_attack import pitch_players
        f=np.full((1080,2340,3),(36,112,43),np.uint8)
        f[170:229]=(24,30,38)
        f[201:218,300:313]=(26,60,185)
        f[218:238,299:312]=(12,22,73)
        f[450:478,815:836]=(26,60,185)
        f[479:507,816:834]=(12,22,73)
        m,_,_,_=pitch_players(f,(1320,460),own_color='blue',rival_color='red')
        self.assertEqual(len(m),1)
        self.assertLess(abs(m[0][1]),60)

    def test_goal_camera_input_is_not_repeated_on_a_transient_frame(self):
        from pitch_only import goal_keeper_cursor
        f=np.full((1080,2340,3),(32,112,43),np.uint8)
        f[440:464,1988:2007]=(24,24,24)
        with patch('pitch_only.selection_cursors',return_value=((1550,160),(1999,408))):
            self.assertEqual(goal_keeper_cursor(f,False),(1999,408))
            self.assertIsNone(goal_keeper_cursor(f,True))
        c=CameraCoach()
        with patch('pitch_only.open_view',return_value=True), patch('pitch_only.restart_view',side_effect=(True,False,True)), patch('pitch_only.goal_net_view',return_value=True), patch('pitch_only.visible_markers',return_value=()):
            self.assertEqual(c.decide(f,1.).kind,'switch_view')
            self.assertIsNone(c.decide(f,1.4))
            self.assertIsNone(c.decide(f,1.6))

    def test_marseille_turns_up_against_a_defender_moving_alongside(self):
        from pitch_only import alongside_marseille
        foe=(39,-13); ways=((110,0),(100,-38),(80,-65),(80,65),(40,-62))
        open_route=alongside_marseille(foe,((42,-15),),(16,4),ways,(foe,))
        self.assertIsNotNone(open_route)
        cut,exit_lane=open_route
        self.assertGreater(cut[1]*exit_lane[1],0)
        self.assertIsNone(alongside_marseille(foe,((59,-13),),(10,0),ways,(foe,)))
        self.assertIsNone(alongside_marseille(foe,((42,-15),),(16,4),ways,(foe,(-15,-30),(-15,30))))
        self.assertEqual(alongside_marseille(foe,((42,-15),),(16,4),((80,65),),(foe,)),
                         ((-26,52),(80,65)))

    def test_reference_double_touch_checks_both_distances_and_angle(self):
        from pitch_only import reference_double_touch
        self.assertIsNotNone(reference_double_touch(((46,-4),(25,-61)),(11,1)))
        self.assertIsNone(reference_double_touch(((51,-4),),(11,1)))
        self.assertIsNotNone(reference_double_touch(((51,-4),),(11,1),55))
        self.assertIsNone(reference_double_touch(((57,-4),),(11,1),55))
        self.assertIsNone(reference_double_touch(((28,-34),),(11,1)))
        self.assertIsNone(reference_double_touch(((46,-4),),(24,0)))
        self.assertIsNone(reference_double_touch(((46,-4),),None))

    def test_local_havertz_blocks_lane_when_wide_detector_misses_him(self):
        from pitch_only import nearby_obstacles, burst_outlet, lane_gap
        press=(50,-5)
        obstacles=nearby_obstacles((),(press,(27,-60),(143,-46)))
        self.assertLess(lane_gap((110,0),obstacles),28)
        self.assertEqual(burst_outlet(press,((110,0),(80,65)),obstacles),(80,65))

    def test_burst_has_to_go_beyond_the_defender_in_a_visible_lane(self):
        from pitch_only import burst_outlet
        rival=(50,20)
        self.assertEqual(burst_outlet(rival,((110,0),(100,42),(90,-60),(19,-80)),(rival,)),(90,-60))
        self.assertIsNone(burst_outlet(rival,((110,0),(100,42),(19,-80)),(rival,)))
        self.assertIsNone(burst_outlet(rival,((90,-60),),(rival,(44,-28))))

    def test_square_defender_can_be_tracked_without_rushing(self):
        from pitch_only import marked_head_on
        self.assertEqual(marked_head_on(((57.,3.),),((55.,3.),),(1.,0.)),(55.,3.))
        self.assertIsNone(marked_head_on(((47.,3.),),((59.,3.),),(1.,0.)))
        self.assertIsNone(marked_head_on(((57.,3.),),((55.,3.),),(0.,1.)))

    def test_horizontal_feint_needs_two_forward_ball_touches(self):
        from pitch_only import horizontal_feint_cue
        self.assertEqual(horizontal_feint_cue((35,99),(32,99),(110,0),same_player=True,dt=.2),(1.,0.))
        self.assertIsNone(horizontal_feint_cue((14,99),(32,99),(110,0),same_player=True,dt=.2))
        self.assertIsNone(horizontal_feint_cue((35,99),(32,99),(80,65),same_player=True,dt=.2))
        self.assertIsNone(horizontal_feint_cue((35,99),(32,99),(110,0),same_player=False,dt=.2))

    def test_cover_continues_down_the_center_if_not_yet_goal_side(self):
        from pitch_only import goal_side_cover, carry_cover
        self.assertEqual(goal_side_cover((-38.,0.)),(-70.,0.))
        self.assertIsNone(goal_side_cover((100.,0.)))
        self.assertEqual(carry_cover((1.,(500,500),(-35,5)),1.24,(512,504)),(-35,5))
        self.assertIsNone(carry_cover((1.,(500,500),(-35,5)),1.35,(512,504)))
        self.assertIsNone(carry_cover((1.,(500,500),(-35,5)),1.20,(590,504)))

    def test_square_defender_steps_into_confirmed_press(self):
        from pitch_only import pressure_vector
        self.assertEqual(pressure_vector((85,0),(90,0),.16),(85,0))
        self.assertIsNone(pressure_vector((190,0),(195,0),.16))
        self.assertEqual(pressure_vector((-38,0),(-38,0),.16),(-70,0))

    def test_defender_reacquisition_never_renews_the_motion_lease(self):
        f=np.zeros((1080,2340,3),np.uint8)
        f[538:552,492:506]=(190,22,40)
        c=CameraCoach()
        c.cover_hold=(1.,(500,500),(-35,5))
        with patch('pitch_only.open_view',return_value=True), patch('pitch_only.visible_markers',return_value=()):
            self.assertEqual(c.decide(f,1.20).kind,'cover steer')
            self.assertIsNone(c.decide(f,1.35))

    def test_regain_needs_the_same_ball_and_no_opposing_touch(self):
        from pitch_only import regain_evidence
        from pitch_view import Touch
        touch=Touch((1202,390),(1175,497))
        self.assertFalse(regain_evidence(touch,None,None))
        self.assertFalse(regain_evidence(touch,(1194,460),None))
        self.assertFalse(regain_evidence(touch,(1175,497),(16,7)))
        self.assertFalse(regain_evidence(None,(1175,497),None))
        self.assertTrue(regain_evidence(touch,(1172,496),None))

    def test_weak_ball_evidence_cannot_turn_defending_into_attacking(self):
        from pitch_only import ownership_evidence
        from pitch_view import Touch
        self.assertTrue(ownership_evidence(None,True,(),True))
        self.assertFalse(ownership_evidence(None,True,(),True,just_defended=True))
        self.assertTrue(ownership_evidence(Touch((500,500),(527,589)),False,(),True,just_defended=True))

    def test_defender_steps_across_a_closing_lane_before_retreating(self):
        from pitch_only import intercept_lane
        self.assertEqual(intercept_lane((70,48),(88,32),.2),(0.,66.4))
        self.assertEqual(intercept_lane((-35,40),(-21,41),.2,home_axis_y=-40),(-90,16.0))
        self.assertEqual(intercept_lane((95,22),(86,18),.2),(0.,15.84))
        self.assertEqual(intercept_lane((25,40),(55,32),.7),(-7.,28.799999999999997))
        self.assertLessEqual(intercept_lane((70,48),(88,32),.2)[0],0.)

class VisibleSpacePriority(unittest.TestCase):
    def test_uses_open_exit_around_head_on_defender_before_passing(self):
        from pitch_only import space_pressure_choice
        rivals=((49,0),(85,62))
        a,route=space_pressure_choice((((105,-65),26),((100,65),6)),rivals,rivals,
                                     ((0,120),),(0,1),rivals[0],True)
        self.assertEqual(a.kind,'solo double touch')
        self.assertLess(route[0][1],0)

    def test_blocked_dribble_prefers_visible_pass_or_turn(self):
        from pitch_only import space_pressure_choice
        rivals=((60,0),)
        def choose(facing):
            return space_pressure_choice((((100,0),12),),rivals,rivals,((0,110),),facing,rivals[0],True)[0]
        self.assertEqual(choose((0,1)).kind,'pass')
        self.assertEqual(choose((1,0)).kind,'turn')

    def test_clears_only_with_no_verified_route_or_passing_lane(self):
        from pitch_only import space_pressure_choice
        rivals=((60,0),)
        args=(rivals,rivals,((100,0),),(1,0),rivals[0],True)
        self.assertEqual(space_pressure_choice((((100,0),12),),*args)[0].kind,'clear')
        self.assertIsNone(space_pressure_choice((((80,65),43),),*args)[0])
        self.assertIsNone(space_pressure_choice((),*args)[0])

class PressureVisibility(unittest.TestCase):
    def test_visible_body_still_counts_when_close_detector_misses(self):
        from pitch_only import watched_press
        self.assertEqual(watched_press(((48,6),(101,0)),()),(48,6))
        self.assertIsNone(watched_press(((-42,0),(100,0)),()))

    def test_no_possession_still_exposes_detected_defender_geometry(self):
        from pitch_only import observed_space
        space=observed_space(False,((100,0),),((48,0),),(10,0))
        self.assertEqual(space[1],((-48,0),))
        self.assertEqual(space[2],(((-100,0),0.),))
        self.assertEqual(space[4],(-10,0))
        self.assertFalse(space[5])

class PressureContinuity(unittest.TestCase):
    def test_recent_shirt_can_veto_but_expires_or_is_replaced(self):
        from pitch_only import recent_pressure_blockers
        sample=(1.,(100,400),((90,0),))
        self.assertEqual(recent_pressure_blockers(sample,1.12,(100,400),()),((90,0),))
        self.assertFalse(recent_pressure_blockers(sample,1.23,(100,400),()))
        self.assertFalse(recent_pressure_blockers(sample,1.12,(100,400),((91,0),)))
        self.assertFalse(recent_pressure_blockers(sample,1.12,(160,400),()))

    def test_ball_reacquisition_needs_fresh_matching_positions(self):
        from pitch_only import midrange_control
        confirmed=(1.,(100,400),(102,535))
        self.assertTrue(midrange_control(None,confirmed,1.2,(104,400),(106,535),'own'))
        self.assertFalse(midrange_control(None,confirmed,1.2,(104,400),None,'unknown'))
        self.assertFalse(midrange_control(None,confirmed,1.2,(104,400),(106,535),'rival'))
        self.assertFalse(midrange_control(None,confirmed,1.35,(104,400),(106,535),'own'))

class EarlierPressure(unittest.TestCase):
    def test_90_pixel_closing_defender_can_trigger_skill_only_with_exit(self):
        from pitch_only import early_pressure_choice
        from press_timing import PressTiming
        defender=(89.,0.)
        timing=PressTiming(defender,89,86,.40)
        action,route=early_pressure_choice(timing,(((135,-78),42),),(defender,),(),None,True)
        self.assertEqual(action.kind,'solo double touch')
        self.assertLess(route[0][1],0)
        self.assertIsNone(early_pressure_choice(None,(((135,-78),42),),(defender,),(),None,True)[0])
        self.assertIsNone(early_pressure_choice(PressTiming(defender,89,86,.09),(((135,-78),42),),
                                               (defender,),(),None,True)[0])

    def test_turns_for_a_back_pass_under_approaching_pressure(self):
        from pitch_only import early_pressure_choice
        from press_timing import PressTiming
        defender=(89.,0.)
        timing=PressTiming(defender,89,86,.40)
        args=(timing,(((110,0),0),),(defender,),((-130,-50),))
        self.assertEqual(early_pressure_choice(*args,(1,0),True)[0].kind,'turn')
        self.assertEqual(early_pressure_choice(*args,(-1,0),True)[0].kind,'pass')

    def test_early_pressure_release_can_see_longer_clear_outlet(self):
        from pitch_only import pressure_outlet,visible_pass_lanes
        self.assertEqual(visible_pass_lanes(((-400,-80),),((85,0),)),())
        self.assertEqual(pressure_outlet(((-400,-80),),((85,0),),(-1,0)).kind,'pass')
