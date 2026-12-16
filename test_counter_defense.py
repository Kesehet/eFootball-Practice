import unittest

from tactics import PITCH_W, Radar, choose_defense


class CounterDefenseTests(unittest.TestCase):
    def test_defender_cuts_inside_during_unlabelled_counter_in_both_halves(self):
        for attack_right in (True, False):
            def p(x, y):
                return (x if attack_right else PITCH_W-x, y)
            radar = Radar((p(105, 65),), (p(51, 135),), None, True, p(55, 110), p(65, 94), 'loose')
            before = Radar(ball=p(61, 111), controls_visible=True, phase='loose')
            play = choose_defense(radar, attack_right, previous=before, sample_seconds=.27)
            self.assertEqual(play.kind, 'cover')
            self.assertLess(abs(play.target[0]-p(0, 0)[0]), 55)
            self.assertLess(play.target[1], 110)

    def test_fast_ball_without_dribble_evidence_remains_recoverable(self):
        radar = Radar(((105, 65),), ((51, 135),), None, True, (55, 110), (65, 94), 'loose')
        before = Radar(ball=(69, 110), controls_visible=True, phase='loose')
        play = choose_defense(radar, previous=before, sample_seconds=.23)
        self.assertEqual(play.kind, 'recover')
