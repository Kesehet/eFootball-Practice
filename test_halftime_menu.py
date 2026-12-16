import unittest
import numpy as np
from tactics import HEIGHT, WIDTH, match_interval


class HalftimeMenuTests(unittest.TestCase):
    def test_45_minute_card_with_next_button_resumes_and_missing_colon_does_not(self):
        f = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        f[380:620,300:2100] = 255
        f[665:850,300:1160] = 255
        f[940:1030,1780:2190] = (0, 142, 250)
        for x in (1161, 1183, 1219, 1243):
            f[60:87,x:x+16] = (242, 245, 45)
        f[68:72,1207:1211] = (242, 245, 45)
        f[84:88,1207:1211] = (242, 245, 45)
        self.assertEqual(match_interval(f), 'halftime-menu')
        f[67:89,1206:1212] = 0
        self.assertIsNone(match_interval(f))
