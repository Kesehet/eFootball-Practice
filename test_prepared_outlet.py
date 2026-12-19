import unittest
from dataclasses import replace

from phone import PendingPlay, plan_after_ground_pass, prepared_outlet_position
from space_play import choose_space_play
from tactics import Play, Radar, Reception

SOURCE, RECEIVER, FORWARD, BACK = (94,77), (122,77), (151,77), (112,54)
MARKERS = ((165,117), (169,35), (185,101), (201,55), (241,77))


class PreparedOutletTests(unittest.TestCase):
    def setup_play(self):
        pending = PendingPlay(Play('pass', RECEIVER, 'build'), SOURCE, 0,
                              Reception(SOURCE, RECEIVER))
        loose = Radar((RECEIVER, FORWARD, BACK), MARKERS, controls_visible=True,
                      selected=RECEIVER, ball=(117,77), phase='loose')
        plan_after_ground_pass(pending, loose, True, .80, (), prefer_forward=True)
        settled = (125,77)
        live = replace(loose, ball=settled, carrier=settled, selected=settled, phase='own', heading=(1,0))
        return pending, live

    def test_plans_forward_before_reception_but_waits_for_actual_touch(self):
        pending, live = self.setup_play()
        self.assertEqual(pending.preview.receiver, FORWARD)
        self.assertIsNone(prepared_outlet_position(pending, live, .88, True))
        pending.trap_origin, pending.trap_target = RECEIVER, (129,77)
        self.assertEqual(prepared_outlet_position(pending, live, .88, True), FORWARD)

    def test_abstains_when_touch_did_not_move_rightly_or_evidence_is_stale(self):
        pending, live = self.setup_play()
        pending.trap_origin, pending.trap_target = RECEIVER, (129,77)
        stationary = replace(live, selected=RECEIVER, carrier=RECEIVER, ball=RECEIVER)
        self.assertIsNone(prepared_outlet_position(pending, stationary, .88, True))
        self.assertIsNone(prepared_outlet_position(pending, live, 1.40, True))
        self.assertIsNone(prepared_outlet_position(pending, replace(live, phase='loose'), .88, True))

    def test_live_forward_lane_is_scored_but_still_cannot_bypass_press_or_facing(self):
        _, live = self.setup_play()
        opts=dict(prepared_outlet=FORWARD, allow_carry=False, allow_turn=False,
                  allow_run=False, allow_through=False, possession_first=True)
        chosen = choose_space_play(live, **opts)
        self.assertEqual(chosen.reason, 'Prepared forward outlet')
        self.assertEqual(chosen.receiver, FORWARD)
        blocked = replace(live, opponents=(*MARKERS,(137,77),(150,77)))
        alternative = choose_space_play(blocked, **opts)
        self.assertFalse(alternative and alternative.receiver == FORWARD)
        self.assertIsNone(choose_space_play(live, require_visual=True, **opts))


if __name__ == '__main__':
    unittest.main()
