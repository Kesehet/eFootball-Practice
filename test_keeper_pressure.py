import unittest
from dataclasses import replace
from space_play import choose_space_play
from tactics import Radar, choose_defense, PITCH_W

KEEPER = (10,78)
TEAM = (KEEPER,(41,91),(36,61),(54,117),(56,35),(80,74))
DISTANT = ((80,20),(90,130),(105,15),(132,95),(145,77),(173,22),(186,98),(212,125))
PRESS = ((13,92),(18,68),(44,80),(70,45),(145,77))


def own(point, opponents, heading=(1,0), teammates=TEAM):
    return Radar(teammates, opponents, point, True, point, point, 'own', heading=heading)


class KeeperPressureTests(unittest.TestCase):
    def test_keeper_clears_when_pressed_and_cannot_release_a_safe_pass(self):
        plan = choose_space_play(own(KEEPER,PRESS), protect_own_goal=True, possession_first=True)
        self.assertEqual(plan.kind,'clear')
        self.assertGreater(plan.target[0],KEEPER[0]+40)
        self.assertGreater(abs(plan.target[1]-77.5),40)

    def test_keeper_keeps_the_ball_when_a_quick_outlet_exists(self):
        play = choose_space_play(own(KEEPER,DISTANT), protect_own_goal=True, possession_first=True)
        self.assertEqual(play.kind,'pass')
        self.assertIn(play.receiver,TEAM[1:])

    def test_can_recycle_only_with_time_and_safe_next_pass(self):
        state = own((30,84), DISTANT, heading=(-1,0))
        self.assertEqual(choose_space_play(state, protect_own_goal=True, possession_first=True).receiver, KEEPER)
        missing_markers = replace(state, opponents=DISTANT[:-1])
        incomplete = choose_space_play(missing_markers, protect_own_goal=True, possession_first=True)
        self.assertFalse(incomplete and incomplete.receiver == KEEPER)
        under_press = replace(state, opponents=((13,69),(19,86),*DISTANT[2:]))
        play = choose_space_play(under_press, protect_own_goal=True, possession_first=True)
        self.assertFalse(play and play.receiver == KEEPER)

    def test_clearance_is_mirrored_when_attacking_left(self):
        flip = lambda p:(PITCH_W-p[0],p[1])
        state = own(flip(KEEPER),tuple(map(flip,PRESS)),heading=(-1,0),teammates=tuple(map(flip,TEAM)))
        play = choose_space_play(state,False,protect_own_goal=True,possession_first=True)
        self.assertEqual(play.kind,'clear')
        self.assertLess(play.target[0],state.carrier[0]-40)

    def test_central_threat_prioritises_shot_lane(self):
        ball, selected = (61,82),(32,115)
        state = Radar(((8,77),selected,(41,42),(86,76)),((61,82),(52,117),(42,55)),
                      controls_visible=True,selected=selected,ball=ball,phase='opponent')
        play = choose_defense(state,protect_center=True)
        self.assertEqual(play.kind,'cover')
        self.assertEqual(play.lane,(ball,(0,77.5)))
        self.assertTrue(play.dash)
        already_covering = replace(state,selected=(26,81))
        self.assertIsNone(choose_defense(already_covering,protect_center=True))

    def test_double_touch_and_turn_are_separate_safe_midfield_choices(self):
        pos = (125,77)
        other = ((160,110),(168,44),(216,52),(246,78))
        a = own(pos, ((129,85), *other), teammates=())
        b = own(pos, ((137,77), *other), teammates=())
        flags = dict(possession_first=True,allow_feint=True,midfield_feints=True)
        self.assertEqual(choose_space_play(a,**flags).kind,'solo double touch')
        self.assertEqual(choose_space_play(b,**flags).kind,'solo marseille turn')
        congested = replace(b, opponents=(*b.opponents,(126,94),(124,60)))
        p = choose_space_play(congested,**flags)
        self.assertFalse(p and p.kind in ('solo double touch','solo marseille turn'))

    def test_short_goal_kick_requires_a_clear_nearby_outlet(self):
        from tactics import Radar, goal_kick_outlet
        ours=((24,47),(42,83),(80,77),(90,60),(94,100))
        rivals=((31,79),(41,83),(70,81),(77,48),(74,100))
        self.assertEqual(goal_kick_outlet((9,75),Radar(teammates=ours,opponents=rivals),True),(24,47))
        self.assertIsNone(goal_kick_outlet((9,75),Radar(teammates=ours,opponents=rivals+((24,47),)),True))
        self.assertIsNone(goal_kick_outlet((9,75),Radar(teammates=ours,opponents=()),True))


if __name__ == '__main__':
    unittest.main()
