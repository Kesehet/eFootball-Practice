import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tactics import HEIGHT, WIDTH, RADAR_X, RADAR_Y, read_radar


class RadarProfileTests(unittest.TestCase):
    def make_frame(self, mint_count=8):
        frame = np.full((HEIGHT, WIDTH, 3), (40, 110, 30), np.uint8)
        frame[64:72, 2085:2100] = 220
        for x, count, color in ((65, 8, (199, 187, 115)),
                                (191, mint_count, (148, 181, 159))):
            for i in range(count):
                cv2.circle(frame, (RADAR_X+x, RADAR_Y+13+17*i), 5, color, 2)
        return frame

    def test_profile_separates_and_does_not_double_count_two_kit_colours(self):
        frame = self.make_frame()
        with patch.dict('os.environ', {'EFOOTBALL_RADAR_PROFILE': ''}):
            self.assertFalse(read_radar(frame).controls_visible)
        with patch.dict('os.environ', {'EFOOTBALL_RADAR_PROFILE': 'gold-mint'}):
            radar = read_radar(frame)
            self.assertTrue(radar.controls_visible)
            self.assertEqual(len(radar.teammates), 8)
            self.assertEqual(len(radar.opponents), 8)
            self.assertTrue(all(abs(x-65) < 1 for x, _ in radar.teammates))
            self.assertTrue(all(abs(x-191) < 1 for x, _ in radar.opponents))

    def test_profile_abstains_without_both_teams(self):
        with patch.dict('os.environ', {'EFOOTBALL_RADAR_PROFILE': 'gold-mint'}):
            self.assertFalse(read_radar(self.make_frame(mint_count=3)).controls_visible)
