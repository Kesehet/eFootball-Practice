import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from phone import Drill, kickoff_in_flight, progress_toward
from tactics import Play, Radar, kickoff_outlet


class RecoveryTests(unittest.TestCase):
    def test_directional_progress_distinguishes_backward_and_sideways_movement(self):
        self.assertEqual(progress_toward((100, 70), (120, 70), (94, 70)), -6)
        self.assertEqual(progress_toward((100, 70), (80, 70), (94, 70)), 6)
        self.assertEqual(progress_toward((100, 70), (120, 70), (100, 76)), 0)

    def run_feed(self, planner, next_origin=None, origin=(140, 77)):
        stop = threading.Event()
        frame = np.zeros((4, 4, 3), np.uint8)
        commands = []
        attack_flags = []

        class Feed:
            error = None
            fallback_until = 0
            start_touch = Mock()

            @property
            def latest(self):
                return time.monotonic(), frame

            def gesture(self, play, carrier, **kwargs):
                commands.append(play.kind)
                if play.kind == 'pass':
                    stop.set()

        def radar(*args):
            position = next_origin if commands and next_origin is not None else origin
            return Radar(((165, 77),), (), position, True, position, position, 'own')

        def choose(radar_state, *args, **kwargs):
            attack_flags.append(kwargs['allow_sprint'])
            return planner(radar_state, **kwargs)

        guard = threading.Timer(2.0, stop.set)
        guard.start()
        try:
            with patch('phone.read_radar', side_effect=radar), patch('phone.read_set_piece', return_value=None), patch(
                    'phone.match_scoreboard_visible', return_value=False), patch('phone.choose_space_play', side_effect=choose):
                logger = Mock()
                Drill(Feed(), True, logger, stop, Mock(), allow_feint=False).run()
        finally:
            guard.cancel()
        return commands, attack_flags, [call.args[0] for call in logger.call_args_list]

    def test_one_transient_deep_own_phase_never_emits_an_attack(self):
        def planner(radar, **kwargs):
            return Play('pass', (50, 77), 'Outlet', (50, 77)) if not kwargs['allow_sprint'] else None

        commands, flags, _ = self.run_feed(planner, origin=(14, 77))
        # A guard delays attacking in the box, but does not block it forever.
        self.assertEqual(commands, ['pass'])
        self.assertGreater(len(flags), 10)

    def test_kickoff_uses_less_exposed_outlet_and_rotates_on_failure(self):
        origin = (132, 78)
        close, upper, lower = (124, 99), (110, 53), (110, 102)
        radar = Radar((close, upper, lower), ((149, 89), (150, 115), (161, 75)), origin)
        choice = kickoff_outlet(radar, True)
        self.assertIn(choice, (upper, lower))
        self.assertNotEqual(kickoff_outlet(radar, True, avoid=(choice,)), choice)

    def test_only_extends_kickoff_timeout_for_ball_on_the_right_path(self):
        origin, target, moving_ball = (132, 77), (179, 91), (148, 82)
        phase = lambda ball, selected, state: Radar(ball=ball, selected=selected, phase=state)
        self.assertTrue(kickoff_in_flight(origin, target, phase(moving_ball, (177, 92), 'loose')))
        self.assertFalse(kickoff_in_flight(origin, target, phase((114, 69), target, 'loose')))
        self.assertFalse(kickoff_in_flight(origin, target, phase(moving_ball, (147, 82), 'loose')))
        self.assertFalse(kickoff_in_flight(origin, target, phase(moving_ball, target, 'opponent')))

    def test_does_not_press_during_unresolved_kickoff_pass(self):
        stop = threading.Event()
        frame = np.zeros((4, 4, 3), np.uint8)
        origin = (132, 77)
        teammates = ((123, 98), (110, 55), (110, 102), (95, 97), (86, 113),
                     (86, 44), (55, 68), (55, 85), (10, 77))
        opponents = tuple((264-x, y) for x,y in teammates)
        opening = Radar(teammates, opponents, origin, True, origin, origin, 'own')
        commands = []
        sent = None
        receiver = None

        class Feed:
            error = None
            fallback_until = 0
            start_touch = Mock()

            @property
            def latest(self):
                return time.monotonic(), frame

            def gesture(self, play, carrier, **kwargs):
                nonlocal sent, receiver
                commands.append(play.kind)
                if play.kind == 'kickoff':
                    sent, receiver = time.monotonic(), play.target

        def radar(_):
            if sent is None:
                return opening
            if time.monotonic()-sent < .86:
                return Radar(teammates, opponents, None, True, (127, 82), (129, 77), 'loose')
            return Radar(tuple(p for p in teammates if p != receiver), opponents, receiver, True,
                         receiver, receiver, 'own')

        def logger(message):
            if 'Intended receiver confirmed for kickoff' in message:
                stop.set()

        guard = threading.Timer(2.0, stop.set)
        guard.start()
        try:
            with patch('phone.read_radar', side_effect=radar), patch('phone.read_set_piece', return_value=None), patch(
                    'phone.choose_space_play', return_value=None), patch(
                    'phone.choose_defense', return_value=Play('press', (127, 82), 'Loose')):
                stats = Drill(Feed(), True, logger, stop, Mock(), allow_feint=False)
                stats.run()
        finally:
            guard.cancel()
        self.assertEqual(commands, ['kickoff'])
        self.assertEqual(stats.stats.restarts, 1)

    def test_failed_turn_is_not_resubmitted_before_replanning(self):
        def planner(radar, **kwargs):
            if kwargs['failed']:
                return Play('pass', (165, 77), 'Outlet', (165, 77))
            return Play('turn', (147, 77), 'Line up')

        commands, flags, logs = self.run_feed(planner)
        self.assertEqual(commands, ['turn', 'pass'])
        self.assertFalse(flags[0])
        self.assertIn(True, flags)
        self.assertTrue(any('Turn unconfirmed' in line for line in logs))

    def test_backward_sprint_is_rejected_not_counted_as_a_success(self):
        def planner(radar, **kwargs):
            if kwargs['failed']:
                return Play('pass', (165, 77), 'Outlet', (165, 77))
            if kwargs['allow_sprint']:
                return Play('solo sprint', (160, 77), 'Run')
            return None

        commands, _, logs = self.run_feed(planner, (135, 77))
        self.assertEqual(commands, ['solo sprint', 'pass'])
        self.assertTrue(any('moved opposite' in line for line in logs))
        self.assertFalse(any('Sprint retained' in line for line in logs))
