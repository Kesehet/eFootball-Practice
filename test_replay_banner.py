import unittest

import numpy as np

from tactics import HEIGHT, WIDTH, replay_banner


class ReplayBannerTests(unittest.TestCase):
    def test_title_requires_six_glyphs_and_navy_margins(self):
        for shift in (-41, 0, 41):
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame[60:108,250+shift:590+shift]=(10, 12, 105)
            for x, width, y, height in ((370,16,74,22),(391,14,80,16),(409,15,78,22),
                                        (428,5,72,24),(436,14,80,16),(455,14,78,24)):
                frame[y:y+height,x+shift:x+shift+3]=(231, 234, 10)
                frame[y:y+3,x+shift:x+shift+width]=(231, 234, 10)
            self.assertTrue(replay_banner(frame))
            frame[60:75,265+shift:360+shift]=0
            frame[75:108,265+shift:360+shift]=0
            self.assertFalse(replay_banner(frame))
