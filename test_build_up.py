import unittest

from space_play import build_up_lines, choose_space_play
from tactics import PITCH_W, Radar


TEAM = ((13,77), (62,40), (65,77), (63,110), (66,124),
        (102,33), (108,77), (110,120), (149,43), (155,77), (152,117))
OPPONENTS = ((194,16), (195,143), (247,77))


class BuildUpTests(unittest.TestCase):
    def pick(self, origin, opponents=OPPONENTS, attack_right=True, **extra):
        def view(p):
            return p if attack_right else (PITCH_W-p[0],p[1])
        origin = view(origin)
        radar = Radar(tuple(map(view,TEAM)), tuple(map(view,opponents)), origin, True, origin, origin,
                      'own', heading=(1 if attack_right else -1,0))
        return choose_space_play(radar, attack_right, possession_first=True, allow_run=False,
                                 allow_turn=False, allow_carry=False, structured_build_up=True, **extra)

    def test_connected_back_to_mid_to_forward(self):
        first = self.pick((65,77))
        self.assertEqual(first.reason,'Build-up: back line to midfield')
        self.assertEqual(first.receiver, (108,77))
        second = self.pick(first.receiver)
        self.assertEqual(second.reason,'Build-up: midfield to forward line')
        self.assertEqual(second.receiver,(155,77))

    def test_same_progression_when_attacking_left(self):
        first = self.pick((65,77), attack_right=False)
        self.assertEqual(first.reason,'Build-up: back line to midfield')
        self.assertEqual(first.receiver,(PITCH_W-108,77))

    def test_press_closes_direct_link_and_allows_a_safe_wide_outlet(self):
        play = self.pick((65,77), ((80,77),(130,77),(240,73)))
        self.assertEqual(play.receiver,(110,120))
        self.assertNotEqual(play.receiver,(108,77))

    def test_structured_plan_changes_the_choice_when_center_exit_is_blocked(self):
        opponents = ((130,80), (111,29), (154,120), (137,101), (247,77))
        origin = (65,77)
        frame = Radar(TEAM, opponents, origin, True, origin, origin, 'own', heading=(1,0))
        regular = choose_space_play(frame, possession_first=True, allow_run=False, allow_turn=False,
                                    allow_carry=False)
        self.assertEqual(regular.receiver, (108,77))
        planned = self.pick(origin, opponents)
        self.assertEqual(planned.receiver, (110,120))
        self.assertEqual(planned.reason, 'Build-up: back line to midfield')

    def test_holds_if_no_safe_forward_pass_or_visual_alignment(self):
        self.assertIsNone(self.pick((108,77), ((80,77),(130,77),(240,73))))
        self.assertIsNone(self.pick((108,77), require_visual=True))

    def test_incomplete_or_evenly_spaced_team_is_not_labelled(self):
        self.assertEqual(build_up_lines(TEAM[:6], True), {})
        self.assertEqual(build_up_lines(tuple((70+5*i,25+8*i) for i in range(11)), True), {})


if __name__ == '__main__':
    unittest.main()
