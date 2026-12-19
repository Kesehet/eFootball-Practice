"""Tests for the opt-in, frame-aligned match diagnostics."""
import json
import unittest
from types import SimpleNamespace

from match import event_tracer
from phone import measure_gesture


class MatchTraceTests(unittest.TestCase):
    def test_worker_timing_separates_gesture_from_submission(self):
        calls = []
        times = iter((10.07, 10.31))
        started, returned = measure_gesture(
            lambda play, origin, *, hunt_ball: calls.append((play, origin, hunt_ball)),
            'pass', (10, 16), hunt_ball=False, clock=lambda: next(times))
        self.assertEqual(calls, [('pass', (10, 16), False)])
        self.assertEqual((started, returned), (10.07, 10.31))

    def test_short_perception_transitions_are_not_throttled(self):
        lines = []
        trace = event_tracer(lines.append)
        r = SimpleNamespace(phase='loose', controls_visible=True, teammates=(), opponents=(),
                            carrier=None, selected=(103, 62), ball=(106, 61))
        for stamp, phase in ((5, 'loose'), (5.04, 'loose'), (5.08, 'own'), (5.12, 'loose')):
            r.phase = phase
            trace('state', stamp, r)
        events = [json.loads(line.removeprefix('EVENT ')) for line in lines]
        self.assertEqual([(e['frame_stamp'], e['phase']) for e in events],
                         [(5, 'loose'), (5.08, 'own'), (5.12, 'loose')])

    def test_dispatch_does_not_hide_next_observed_pending_state(self):
        lines = []
        trace = event_tracer(lines.append)
        r = SimpleNamespace(phase='own', controls_visible=True, teammates=((20, 15),),
                            opponents=(), carrier=(10, 16), selected=(10, 16), ball=(10, 16))
        play = SimpleNamespace(kind='pass')
        trace('state', 10, r)
        trace('dispatch', 10, r, play, sent_stamp=10.04, target=(20, 15), attack_right=True)
        trace('state', 10.1, r, play)
        trace('state', 10.2, r)
        events = [json.loads(line.removeprefix('EVENT ')) for line in lines]
        self.assertEqual([(e['event'], e['play']) for e in events],
                         [('state', None), ('dispatch', 'pass'), ('state', 'pass'), ('state', None)])
        self.assertEqual(events[1]['frame_stamp'], 10)
        self.assertEqual(events[1]['sent_stamp'], 10.04)
        self.assertEqual(events[1]['target'], [20, 15])


class ReactiveTouchTests(__import__('unittest').TestCase):
    def test_receiver_is_not_actionable_until_visibly_in_control(self):
        from dataclasses import replace
        from phone import PendingPlay, confirmed_ground_reception
        from tactics import Play, Radar, Reception
        origin, target = (70, 70), (100, 70)
        play = PendingPlay(Play('pass', target, 'safe outlet'), origin, 0, Reception(origin, target))
        radar = Radar(carrier=target, selected=target, ball=target, phase='own')
        self.assertTrue(confirmed_ground_reception(play, radar, 2, True))
        self.assertFalse(confirmed_ground_reception(play, radar, 1, True))
        self.assertFalse(confirmed_ground_reception(play, radar, 2, False))
        self.assertFalse(confirmed_ground_reception(play, replace(radar, carrier=origin), 2, True))
        self.assertFalse(confirmed_ground_reception(play, replace(radar, phase='loose'), 2, True))

    def test_defense_can_act_on_confirmed_turnover_but_not_loose_ball(self):
        from dataclasses import replace
        from phone import PendingPlay, reaction_turnover_ready
        from tactics import Play, Radar
        origin, target = (70, 70), (100, 70)
        play = PendingPlay(Play('solo carry', target, 'camera lane'), origin, 0)
        radar = Radar(opponents=((81, 70),), ball=(82, 70), phase='opponent')
        self.assertTrue(reaction_turnover_ready(play, radar, 2))
        self.assertFalse(reaction_turnover_ready(play, radar, 1))
        self.assertFalse(reaction_turnover_ready(play, replace(radar, phase='loose'), 2))
        self.assertFalse(reaction_turnover_ready(play, replace(radar, ball=(95, 75)), 2))
