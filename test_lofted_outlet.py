import unittest
from unittest.mock import Mock
from phone import Phone
from space_play import choose_space_play
from tactics import PITCH_W, Radar


class LoftedOutletTests(unittest.TestCase):
    def test_opt_in_outlet_lifts_over_mid_lane_press_in_each_direction(self):
        for side in (1, -1):
            def p(x, y):
                return x if side > 0 else PITCH_W-x, y
            origin, player = p(58, 77), p(122, 77)
            radar = Radar((player,), (p(82, 77), p(169, 125), p(188, 45)), origin, True,
                          heading=(side, 0))
            flags = dict(allow_carry=False, allow_run=False, allow_through=False, allow_turn=False)
            self.assertIsNone(choose_space_play(radar, side > 0, **flags))
            play = choose_space_play(radar, side > 0, allow_loft=True, **flags)
            self.assertEqual(play.kind, 'lofted pass')
            self.assertEqual(play.receiver, player)
            phone = Mock(); Phone.gesture(phone, play, origin)
            self.assertEqual(phone.send_touch.call_args.args[:3], ('pull', 1760, 735))
            self.assertGreater((phone.send_touch.call_args.args[3]-1760)*side, 0)

    def test_does_not_lob_to_marked_receiver(self):
        radar = Radar(((122, 77),), ((80, 77), (123, 85), (183, 75)), (58, 77),
                      True, heading=(1, 0))
        play = choose_space_play(radar, allow_loft=True, allow_run=False,
                                allow_carry=False, allow_through=False, allow_turn=False)
        self.assertTrue(play is None or play.kind != 'lofted pass')
