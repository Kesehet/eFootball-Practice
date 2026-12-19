import unittest
from unittest.mock import patch
import numpy as np
from pitch_only import CameraCoach
from pitch_view import Touch
from press_timing import PressTiming, plan_skill, time_to_pressure, trial_lead


class PressTimingTest(unittest.TestCase):
    def test_same_gap_different_speeds(self):
        args=(((61,0),), (0,0), (0,0), .2)
        self.assertEqual(time_to_pressure(((85,0),), *args).phase, 'ready')
        self.assertEqual(time_to_pressure(((69,0),), *args).phase, 'early')

    def test_tackle_imminent_prefers_outlet(self):
        timing=time_to_pressure(((60,0),), ((38,0),), (3,0), (3,0), .2)
        self.assertEqual(timing.phase, 'late')
        self.assertEqual(timing.carrier_gap, 38)
        self.assertEqual(timing.ball_gap, 35)

    def test_ambiguous_missing_or_receding_defender_abstains(self):
        self.assertIsNone(time_to_pressure(((82,5),(82,-5)), ((61,0),), (0,0),(0,0),.2))
        self.assertIsNone(time_to_pressure(((60,0),), ((73,0),), (0,0),(0,0),.2))
        self.assertIsNone(time_to_pressure(((85,0),), ((61,0),), None,(0,0),.2))
        self.assertIsNone(time_to_pressure(((85,0),), ((61,0),), (0,0),(0,0),.6))

    def test_camera_waits_on_fresh_plan_but_passes_if_contact_is_imminent(self):
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        touch=Touch(cursor,(1000,590))
        def decide(old,new):
            coach=CameraCoach()
            close=[((old*1440/1024,0),),((new*1440/1024,0),)]
            with patch('pitch_only.open_view',return_value=True), \
                 patch('pitch_only.restart_view',return_value=False), \
                 patch('pitch_only.visible_markers',return_value=(cursor,)), \
                 patch('pitch_only.central_restart',return_value=False), \
                 patch('pitch_only.read_touch',return_value=touch), \
                 patch('pitch_only.local_press',side_effect=close), \
                 patch('pitch_only.pitch_players',return_value=(((72,-68),),(),((115,-65),),(0,0))), \
                 patch('pitch_only.pitch_motion',return_value=(20,0)), \
                 patch('pitch_only.find_spot',return_value=None):
                coach.decide(frame,1.)
                return coach.decide(frame,1.2)
        self.assertEqual(decide(85,61).kind,'steer')
        self.assertEqual(decide(60,38).kind,'pass')

    def test_early_side_look_only_with_closing_opponent_and_fresh_touch(self):
        from pitch_only import early_side_look
        good=PressTiming((55,5),55,53,.25)
        self.assertEqual(early_side_look(good,(2,0),48),(good.defender,55,53))
        self.assertIsNone(early_side_look(good,None,48))
        self.assertIsNone(early_side_look(PressTiming((55,5),55,53,.54),(2,0),48))

    def test_crossing_path_not_a_tackle_forecast(self):
        self.assertIsNone(time_to_pressure(((61,56),),((37,56),),(0,0),(0,0),.2))

    def test_plan_fires_only_on_fresh_rechecked_approach(self):
        first=PressTiming((80,0),80,80,.38)
        near=PressTiming((58,0),58,58,.22)
        plan,fire=plan_skill(1.,first,'solo double touch')
        self.assertFalse(fire)
        _,fire=plan_skill(1.16,near,'solo double touch',plan)
        self.assertTrue(fire)
        self.assertEqual(plan_skill(1.16,None,'solo double touch',plan),(None,False))
        late=PressTiming((38,0),38,38,.07)
        self.assertEqual(plan_skill(1.16,late,'solo double touch',plan),(None,False))
        self.assertFalse(plan_skill(1.4,near,'solo double touch',plan)[1])
        self.assertFalse(plan_skill(1.16,near,'solo marseille turn',plan)[1])

    def test_different_skill_leads_are_independent(self):
        cue=PressTiming((80,0),80,80,.50)
        double,_=plan_skill(1.,cue,'solo double touch')
        marseille,_=plan_skill(1.,cue,'solo marseille turn')
        self.assertLess(marseille.due,double.due)

    def test_controller_fires_only_after_recheck_and_cancels_closed_exit(self):
        frame=np.zeros((1080,2340,3),dtype=np.uint8)
        cursor=(1000,500)
        touch=Touch(cursor,(1000,590))
        def decide(final_ways):
            coach=CameraCoach()
            close=[((d*1440/1024,0),) for d in (100,80,61,49)]
            ways=((115,-67),(76,-72))
            evidence=[(((80,-63),),(),w,(0,0)) for w in (ways,ways,final_ways)]
            with patch('pitch_only.open_view',return_value=True), \
                 patch('pitch_only.restart_view',return_value=False), \
                 patch('pitch_only.visible_markers',return_value=(cursor,)), \
                 patch('pitch_only.central_restart',return_value=False), \
                 patch('pitch_only.read_touch',return_value=touch), \
                 patch('pitch_only.local_press',side_effect=close), \
                 patch('pitch_only.pitch_players',side_effect=evidence), \
                 patch('pitch_only.pitch_motion',return_value=(20,0)), \
                 patch('pitch_only.find_spot',return_value=None):
                for stamp in (1.,1.2):
                    action=coach.decide(frame,stamp)
                    self.assertNotEqual(action.kind,'solo double touch')
                    coach.confirm_dispatch(action,stamp)
                self.assertIsNotNone(coach.skill_plan)
                return coach.decide(frame,1.4)
        self.assertEqual(decide(((115,-67),(76,-72))).kind,'solo double touch')
        self.assertEqual(decide(()).kind,'pass')

    def test_brackets_verified_early_and_late_without_learning_from_generic_loss(self):
        dt='solo double touch'; mt='solo marseille turn'
        self.assertEqual(trial_lead(dt,[(dt,.20,'too late')]),.26)
        self.assertEqual(trial_lead(dt,[(dt,.20,'too late'),(dt,.32,'too early')]),.26)
        self.assertEqual(trial_lead(dt,[(dt,.20,'too late'),(dt,.32,'too early'),(dt,.24,'clean exit')]),.24)
        self.assertEqual(trial_lead(dt,[(dt,.32,'unknown'),(mt,.32,'too late')]),.20)
        self.assertIsNone(trial_lead(dt,[(dt,.32,'too late'),(dt,.20,'too early')]))
