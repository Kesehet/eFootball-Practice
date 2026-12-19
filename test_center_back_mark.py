import unittest
from tactics import PITCH_W, Radar, center_back_mark


class CenterBackMarkTests(unittest.TestCase):
    def test_pair_marks_different_strikers_and_does_not_step_forward(self):
        for right in (True,False):
            def m(x,y):
                return (x if right else PITCH_W-x,y)
            mates=tuple(m(*p) for p in ((8,77),(39,63),(40,91),(44,25),(44,131),
                                         (73,69),(75,110),(100,77),(122,80)))
            rivals=tuple(m(*p) for p in ((30,59),(31,95),(58,108),(72,100),(98,130)))
            covers=[]
            for i in (1,2):
                carries,play=center_back_mark(Radar(teammates=mates,opponents=rivals,
                    selected=mates[i],ball=m(72,100),phase='opponent'),right)
                self.assertTrue(carries)
                self.assertIsNotNone(play)
                self.assertEqual(play.kind,'cover')
                self.assertLessEqual(abs(play.target[0]-m(0,0)[0]),abs(mates[i][0]-m(0,0)[0]))
                covers.append(play.target[1])
            self.assertEqual(covers,[59,95])
            self.assertFalse(center_back_mark(Radar(teammates=mates,opponents=rivals,
                selected=mates[5],ball=m(72,100),phase='opponent'),right)[0])
