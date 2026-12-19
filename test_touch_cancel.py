import unittest
from match_pitch_only import after_cancel, wait_after_gesture
from pitch_only import Action

class CancelSafety(unittest.TestCase):
    def test_waits_then_uses_only_fresh_one_finger_carry(self):
        sprint=Action('space sprint',(110,0),'space')
        self.assertIsNone(after_cancel(sprint,10.85,10))
        self.assertEqual(after_cancel(sprint,11.1,10).kind,'steer')
        self.assertEqual(after_cancel(sprint,11.1,10).vector,(110,0))
        self.assertIs(after_cancel(sprint,13.01,10),sprint)

    def test_no_compound_gesture_or_carry_without_a_current_action(self):
        self.assertIsNone(after_cancel(Action('cover press',(22,12),'press'),11.1,10))
        self.assertIsNone(after_cancel(Action('solo double touch',(30,50),'skill'),11.1,10))
        self.assertIsNone(after_cancel(None,11.1,10))

    def test_extra_ball_release_wait_does_not_delay_skill_follow_through(self):
        self.assertEqual(wait_after_gesture('solo double touch'),0.)
        self.assertEqual(wait_after_gesture('solo marseille turn'),0.)
        self.assertEqual(wait_after_gesture('pass'),.17)
        self.assertEqual(wait_after_gesture('shoot'),.17)
