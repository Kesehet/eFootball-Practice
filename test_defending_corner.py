"""Opponent corner setup isn't an open-play chase."""
from dataclasses import replace
import unittest

import numpy as np

from tactics import HEIGHT, WIDTH, PITCH_H, PITCH_W, Radar, defending_corner


class DefendingCornerTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.frame[31, [235, 333, 485]] = (254, 254, 4)
        self.frame[163:282, 1817:2211] = (255, 255, 255)
        self.radar = Radar(controls_visible=True, ball=(3, PITCH_H-3), phase='loose')

    def test_wait_for_an_opponent_corner_on_either_side(self):
        self.assertTrue(defending_corner(self.frame, self.radar))
        other_end = replace(self.radar, ball=(PITCH_W-3, 3))
        self.assertTrue(defending_corner(self.frame, other_end, attack_right=False))
        self.assertFalse(defending_corner(self.frame, other_end))

    def test_open_play_at_same_location_is_not_suppressed(self):
        self.frame[163:282, 1817:2211] = (80, 125, 50)
        self.assertFalse(defending_corner(self.frame, self.radar))

    def test_no_wait_for_replay_or_ball_leaving_corner(self):
        self.assertFalse(defending_corner(self.frame, replace(self.radar, ball=(18, 139))))
        self.assertFalse(defending_corner(self.frame, replace(self.radar, phase='own')))
        self.frame[31, [235, 333, 485]] = (0, 0, 0)
        self.assertFalse(defending_corner(self.frame, self.radar))
