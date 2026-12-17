"""Tests for the opt-in, frame-aligned match diagnostics."""
import json
import unittest
from types import SimpleNamespace

from match import event_tracer


class MatchTraceTests(unittest.TestCase):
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
