import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from phone import (Drill, PendingPlay, exhibition_attack_ready, ground_pass_verify_after, kickoff_in_flight, late_trap_position,
                   kickoff_verify_after, plan_after_ground_pass, preview_matches_first_touch,
                   progress_toward, through_window_ready)
from tactics import Play, Radar, Reception, kickoff_outlet
from dataclasses import replace


class RecoveryTests(unittest.TestCase):
    def test_early_through_window_requires_stable_touch_control(self):
        self.assertFalse(through_window_ready(True, .38, 3, False))
        self.assertFalse(through_window_ready(True, .38, 2, True))
        self.assertFalse(through_window_ready(False, .38, 3, True))
        self.assertFalse(through_window_ready(True, None, 3, True))
        self.assertTrue(through_window_ready(True, .38, 3, True))
        self.assertTrue(through_window_ready(True, .86, 2, False))

    def test_exhibition_waits_for_opponent_map_after_kickoff_reception(self):
        # The recorded opponent count dropped from 10 to 0, then returned to 9.
        for count, ready in ((10, True), (0, False), (9, True)):
            opponents = tuple((140 + i, 77) for i in range(count))
            radar = Radar(opponents=opponents, controls_visible=True, phase='own',
                          ball=(110.8, 102.3), carrier=(110.8, 102.3))
            self.assertEqual(exhibition_attack_ready(radar, exhibition_seen=True), ready)
        self.assertTrue(exhibition_attack_ready(Radar(), exhibition_seen=False))

    def test_slow_kickoff_keeps_deadline_on_first_touch_only_after_valid_flight(self):
        origin, target = (132.5, 78.5), (109.83, 102.10)
        pending = PendingPlay(Play('kickoff', target, 'outlet'), origin, 0, Mock(target=target))
        first_touch = Radar(carrier=(112.5, 100.5), ball=(112.5, 100.5),
                            selected=(110.88, 101.76), phase='own')
        wide_ball = Radar(ball=(138, 93), selected=target, phase='loose')
        timely_flight = Radar(ball=(129.24, 80.86), selected=(109.65, 102.76), phase='loose')
        self.assertEqual(kickoff_verify_after(pending, wide_ball), 1.85)
        self.assertEqual(kickoff_verify_after(pending, first_touch), 1.85)
        extended = kickoff_verify_after(pending, timely_flight)
        self.assertGreater(extended, 2.16)
        self.assertEqual(kickoff_verify_after(pending, first_touch), extended)

    def test_give_and_go_waits_for_late_visible_flight_without_assuming_reception(self):
        # Recorded give-and-go at 13:17:15; old deadline was about 1.4s.
        origin, target = (206.26, 79.16), (208.57, 108.67)
        pending = PendingPlay(Play('pass and go', target, 'return lane'), origin, 0, Mock())
        stagnant = Radar(carrier=origin, selected=origin, ball=origin, controls_visible=True, phase='own')
        off_lane = Radar(ball=(218, 79), selected=(215, 107), controls_visible=True, phase='loose')
        flight = Radar(ball=(205.9, 82.3), selected=(216.3, 107.4), controls_visible=True, phase='loose')
        self.assertAlmostEqual(ground_pass_verify_after(pending, stagnant, 1.4), 1.4)
        self.assertAlmostEqual(ground_pass_verify_after(pending, off_lane, 1.4), 1.64)
        self.assertFalse(pending.flight)
        self.assertAlmostEqual(ground_pass_verify_after(pending, flight, 1.4), 2.35)
        self.assertTrue(pending.flight)
        self.assertAlmostEqual(ground_pass_verify_after(pending, Radar(phase='own'), 1.4), 2.35)
        self.assertEqual(ground_pass_verify_after(pending, flight, 2.3), 2.65)

    def test_preview_plans_in_flight_but_releases_only_on_matching_controlled_touch(self):
        source, receiver, next_outlet = (100, 77), (123, 77), (143, 83)
        mark = ((135, 94), (145, 60), (180, 50), (190, 97), (220, 77))
        pending = PendingPlay(Play('pass', receiver, 'wall'), source, 0,
                              Reception(source, receiver))
        in_flight = Radar((next_outlet,), mark, controls_visible=True,
                          selected=receiver, ball=(118, 78), phase='loose')
        live = Play('pass', next_outlet, 'outlet', next_outlet)
        with patch('phone.choose_space_play', return_value=live) as planner:
            plan_after_ground_pass(pending, in_flight, True, .80, ())
            forecast = planner.call_args.args[0]
            self.assertEqual(forecast.carrier, receiver)
            self.assertFalse(planner.call_args.kwargs['allow_run'])
            self.assertFalse(preview_matches_first_touch(pending, in_flight, live, .88))
        touch = replace(in_flight, carrier=receiver, ball=receiver, phase='own')
        self.assertTrue(preview_matches_first_touch(pending, touch, live, .88))
        self.assertFalse(preview_matches_first_touch(pending, replace(touch, phase='opponent'), live, .88))
        self.assertFalse(preview_matches_first_touch(pending, replace(touch, selected=(110, 77)), live, .88))
        self.assertFalse(preview_matches_first_touch(pending, touch, replace(live, receiver=(158, 85)), .88))
        self.assertFalse(preview_matches_first_touch(pending, touch, live, 1.32))
        self.assertFalse(preview_matches_first_touch(pending, replace(touch, opponents=mark[1:]), live, .88))

    def test_directional_trap_arms_only_for_a_near_approaching_uncontested_ball(self):
        source, receiver = (100, 77), (123, 77)
        mark = ((135, 90), (150, 60), (180, 50), (190, 97), (220, 77))
        pending = PendingPlay(Play('pass', receiver, 'wall'), source, 0,
                              Reception(source, receiver))
        pending.preview_stamp = .90
        pending.preview = Play('pass', (148, 75), 'next')
        loose = Radar(opponents=mark, controls_visible=True, ball=(116, 77),
                      selected=receiver, phase='loose')
        right = late_trap_position(pending, loose, (112, 77), .80, .90, True)
        self.assertIsNotNone(right)
        self.assertIsNone(late_trap_position(pending, loose, (117, 77), .80, .90, True))
        contested = replace(loose, opponents=mark + ((116, 80),))
        self.assertIsNone(late_trap_position(pending, contested, (112, 77), .80, .90, True))
        pending.trap_target = right
        self.assertIsNone(late_trap_position(pending, loose, (112, 77), .80, .90, True))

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
