import unittest

import numpy as np
from player_roles import RoleGallery, RUN_ROLES, name_band
from space_play import choose_space_play, in_return_corridor
from tactics import Radar


class PlayerRoleTests(unittest.TestCase):
    def test_matching_selected_label_and_abstaining_when_unreadable(self):
        rng = np.random.default_rng(42)
        frame = np.zeros((420, 430, 3), dtype=np.uint8)
        texture = rng.integers(0, 2, (15, 65), dtype=np.uint8) * 230
        frame[270:285, 182:247] = texture[:, :, None]
        template = name_band(frame, 215, 322)[10:25, 105:170]
        gallery = RoleGallery((('Known', 'midfielder', template),))
        self.assertEqual(gallery.identify(frame, ((20, 190), (215, 322))), ('Known', 'midfielder'))
        self.assertIsNone(gallery.identify(frame, ((215, 322), (226, 327))))
        self.assertIsNone(gallery.identify(np.zeros_like(frame), ((215, 322),)))
        self.assertNotIn('defender', RUN_ROLES)
        self.assertNotIn('keeper', RUN_ROLES)
        self.assertIn('forward', RUN_ROLES)

    def test_tiki_taka_prefers_safe_run_but_only_when_allowed(self):
        origin, receiver = (115, 75), (131, 91)
        rivals = ((175, 82), (196, 44), (242, 74))
        def play(opps, allowed):
            return choose_space_play(Radar((receiver,), opps, origin, True),
                                     allow_run=allowed, possession_first=True, tiki_taka=True)
        self.assertEqual(play(rivals, False).kind, 'pass')
        self.assertEqual(play(rivals, True).kind, 'pass and go')
        self.assertNotEqual(play(rivals + ((140, 63),), True).kind, 'pass and go')


    def test_return_corridor_catches_an_early_runner_but_not_a_recycle_or_wide_decoy(self):
        for side in (1, -1):
            def pt(x, y):
                return (x if side == 1 else 264-x, y)
            lane = (pt(99, 75), pt(126, 87))
            self.assertTrue(in_return_corridor(lane, pt(109, 77), side))
            self.assertFalse(in_return_corridor(lane, pt(98, 76), side))
            self.assertFalse(in_return_corridor(lane, pt(117, 101), side))

    def test_return_lane_is_used_only_when_the_pass_is_safe(self):
        origin, receiver = (115, 75), (131, 91)
        rivals = ((175, 82), (196, 44), (242, 74))
        lane = ((108, 90), (132, 90))
        def choose(opponents, return_lane):
            return choose_space_play(Radar((receiver,), opponents, origin, True),
                                     allow_run=False, possession_first=True, tiki_taka=True,
                                     return_lane=return_lane)
        self.assertNotIn('return lane', choose(rivals, None).reason)
        self.assertIn('return lane', choose(rivals, lane).reason)
        self.assertNotIn('return lane', choose(rivals + ((126, 86),), lane).reason)


if __name__ == '__main__':
    unittest.main()
