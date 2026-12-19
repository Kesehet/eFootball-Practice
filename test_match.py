"""Offline checks for Exhibition controls and tracking."""
import unittest
from math import dist
from unittest.mock import Mock, patch
import threading
import time

import cv2
import numpy as np

from phone import Phone, Drill
from space_play import choose_space_play, protected_touch
from tactics import choose_defense, HEIGHT, WIDTH, RADAR_X, RADAR_Y, Play, Radar, read_radar


class ExhibitionTests(unittest.TestCase):
    def test_solid_white_markers_exclude_blue_rims_and_pitch_line(self):
        frame = np.full((HEIGHT, WIDTH, 3), (40, 110, 30), np.uint8)
        frame[64:72, 2085:2100] = 220
        frame[867:1020, 1168:1171] = 189
        for i in range(10):
            for x, color in [(50, (80, 135, 180)), (200, (165, 166, 169))]:
                center = (RADAR_X+x, RADAR_Y+9+15*i)
                cv2.circle(frame, center, 6, (212, 212, 212), -1)
                cv2.circle(frame, center, 4, color, -1)
        state = read_radar(frame)
        self.assertEqual(len(state.teammates), 10)
        self.assertEqual(len(state.opponents), 10)
        self.assertTrue(all(abs(x-200) < 1 for x, _ in state.opponents))

    def test_close_offside_call_in_either_direction(self):
        for right in (True, False):
            def pos(x, y):
                return (x if right else 264-x, y)
            origin = pos(140, 77)
            for x, legal in [(175, True), (190, False), (194, False)]:
                radar = Radar((pos(x, 77),), (pos(190, 22), pos(251, 80)),
                              origin, True, origin, origin, 'own', heading=(1 if right else -1, 0))
                play = choose_space_play(radar, right, allow_carry=False, allow_run=False)
                self.assertEqual(play is not None, legal)

    def test_planning_continues_during_a_hold_without_queuing_touches(self):
        stop, holding = threading.Event(), threading.Event()
        frame = np.zeros((4, 4, 3), np.uint8)
        state = Radar((), (), None, True, (80, 78), (66, 79), 'opponent')

        class Feed:
            error = None
            start_touch = Mock()
            touches = 0

            @property
            def latest(self):
                return time.monotonic(), frame

            def gesture(self, *args, **kwargs):
                self.touches += 1
                holding.set()
                if not stop.wait(2):
                    stop.set()

        feed = Feed()
        decisions = []

        def choose(*args, **kwargs):
            if holding.is_set():
                decisions.append(time.monotonic())
                if len(decisions) == 12:
                    stop.set()
            return Play('press', state.ball, 'Press')

        with patch('phone.read_radar', return_value=state), patch('phone.choose_defense', side_effect=choose):
            Drill(feed, True, Mock(), stop, Mock()).run()
        self.assertEqual(feed.touches, 1)
        self.assertEqual(len(decisions), 12)

    def test_defender_uses_safe_outlet_or_short_escape(self):
        for right in (True, False):
            def pt(x, y):
                return (x if right else 264-x, y)
            origin = pt(117, 78)
            opponents = (pt(129, 78), pt(190, 60), pt(250, 74))
            for outlets in [(), (pt(115, 108),)]:
                state = Radar(outlets, opponents, origin, True, heading=(0, 1) if outlets else (1 if right else -1, 0))
                play = choose_space_play(state, right, allow_feint=True)
                if outlets:
                    self.assertEqual(play.receiver, outlets[0])
                else:
                    self.assertEqual(play.kind, 'solo carry')
                    self.assertLessEqual(dist(origin, play.target), 11)
                    self.assertGreater(dist(play.target, opponents[0]), 12)
                    probe = Mock()
                    Phone.gesture(probe, play, origin)
                    self.assertLess(sum(probe.send_touch.call_args.args[-2:]), 220)

    def test_escape_stays_away_from_touchline(self):
        state = Radar((), ((127, 5), (190, 60), (250, 74)), (115, 5), True, heading=(1, 0))
        play = choose_space_play(state, allow_feint=True)
        self.assertGreater(play.target[1], 9)

    def test_press_obscured_carrier_but_do_not_chase_fast_pass(self):
        state = Radar((), (), None, True, (78, 92), (65, 92), 'loose')
        for x, expected in [(82, True), (95, False)]:
            previous = Radar((), (), None, True, (x, 92), (65, 92), 'loose')
            play = choose_defense(state, previous=previous, sample_seconds=.25)
            self.assertEqual(play.kind == 'press', expected)

    def test_winger_starting_level_can_receive_a_lead_on_either_flank(self):
        for right in (True, False):
            for y in (12, 143):
                def pt(x, y):
                    return (x if right else 264-x, y)
                origin, runner = pt(112, 77), pt(110, y)
                defenders = (pt(188, 82), pt(210, 78), pt(252, 78))
                def plan(old, rivals):
                    state = Radar((runner,), rivals, origin, True, heading=(0, 1 if y > 77 else -1))
                    previous = Radar((old,), rivals, origin, True)
                    return choose_space_play(state, right, previous=previous, sample_seconds=.30)
                play = plan(pt(108, y), defenders)
                self.assertEqual(play.kind, 'through ball')
                self.assertEqual(play.receiver, runner)
                self.assertGreater((play.target[0]-runner[0])*(1 if right else -1), 12)
                self.assertNotEqual(plan(runner, defenders).kind, 'through ball')
                blocked = (*defenders, pt(118, (77+y)/2))
                self.assertNotEqual(plan(pt(108, y), blocked).kind, 'through ball')

    def test_possession_first_prefers_a_safe_short_outlet_to_a_forced_turn(self):
        origin, outlet = (117, 78), (111, 101)
        rivals = ((134, 78), (190, 60), (250, 74))
        state = Radar((outlet,), rivals, origin, True)
        self.assertEqual(choose_space_play(state).kind, 'turn')
        self.assertEqual(choose_space_play(state, possession_first=True).receiver, outlet)
        self.assertNotEqual(choose_space_play(state, possession_first=True,
                                               require_visual=True).kind, 'pass')

    def test_progressive_outlet_requires_a_safe_second_action(self):
        for side in (1, -1):
            def point(x, y):
                return (x if side == 1 else 264-x, y)
            origin, forward, recycle = point(84, 78), point(96, 64), point(89, 65)
            rivals = tuple(point(*p) for p in ((126, 84), (140, 47), (210, 116), (245, 80)))
            def plan(defenders, progressive):
                return choose_space_play(Radar((recycle, forward), defenders, origin, True),
                                         side == 1, possession_first=True, progressive_outlets=progressive)
            self.assertEqual(plan(rivals, False).receiver, recycle)
            self.assertEqual(plan(rivals, True).receiver, forward)
            self.assertEqual(plan(rivals + (point(111, 64),), True).receiver, recycle)

    def test_possession_dribble_opens_a_gap_rather_than_approaching_pressure(self):
        origin, defender = (117, 78), (132, 78)
        state = Radar((), (defender,), origin, True, heading=(1, 0))
        play = choose_space_play(state, possession_first=True)
        self.assertEqual(play.kind, 'solo carry')
        self.assertGreaterEqual(dist(play.target, defender), dist(origin, defender)+2)

    def test_possession_first_rejects_a_contested_through_ball_not_a_clear_runner(self):
        origin, runner, old = (112, 77), (110, 12), (108, 12)
        rivals = ((188, 82), (210, 78), (252, 78))
        def plan(defenders, keep):
            state = Radar((runner,), defenders, origin, True, heading=(0, -1))
            previous = Radar((old,), defenders, origin, True)
            return choose_space_play(state, previous=previous, sample_seconds=.30,
                                     possession_first=keep)
        self.assertEqual(plan(rivals, True).kind, 'through ball')
        contested = (*rivals, (158, 16))
        self.assertEqual(plan(contested, False).kind, 'through ball')
        self.assertNotEqual(plan(contested, True).kind, 'through ball')

    def test_wait_for_a_central_finish_inside_the_box(self):
        for right in (True, False):
            def pt(x, y):
                return (x if right else 264-x, y)
            keeper = pt(260, 78)
            for x, y, shoot in ((215, 77, False), (235, 110, False), (242, 78, True)):
                state = Radar((pt(208, 55),), (keeper, pt(160, 90)), pt(x, y), True)
                play = choose_space_play(state, right)
                self.assertIsNotNone(play)
                self.assertEqual(play.kind == 'shoot', shoot)
            blocked = Radar((pt(215, 52),), (keeper, pt(242, 77)), pt(234, 77), True)
            self.assertNotEqual(choose_space_play(blocked, right).kind, 'shoot')

    def test_sharp_touch_uses_space_beside_first_defender_both_ways(self):
        for side in (1, -1):
            def point(x, y):
                return (x if side == 1 else 264-x, y)
            origin = point(135, 77)
            rivals = tuple(point(*p) for p in ((149, 73), (205, 35), (215, 120), (229, 78), (252, 78)))
            def plan(defenders, enabled, facing=(side, 0)):
                return choose_space_play(Radar((), defenders, origin, True, heading=facing),
                                         side == 1, possession_first=True, allow_sharp=enabled)
            burst = plan(rivals, True)
            self.assertEqual(burst.kind, 'solo sharp touch')
            self.assertGreater((burst.target[0]-origin[0])*side, 15)
            self.assertNotEqual(plan(rivals, False).kind, 'solo sharp touch')
            self.assertNotEqual(plan(rivals, True, (-side, 0)).kind, 'solo sharp touch')
            blocked = rivals + (point(148, 91), point(149, 60))
            self.assertNotEqual(plan(blocked, True).kind, 'solo sharp touch')

    def test_sharp_touch_uses_the_two_touch_backend(self):
        phone = Mock()
        Phone.gesture(phone, Play('solo sharp touch', (160, 77), 'open lane'), (135, 77))
        phone.send_touch.assert_called_once_with('sharp_touch', 470, 690, 680, 690, 82, 36)

    def test_protected_first_touch_cuts_away_from_press_but_looks_forward_when_safe(self):
        origin, intent = (140, 78), (160, 78)
        extras = ((193, 42), (200, 116), (223, 60), (250, 76))
        front = (154, 78)
        away = protected_touch(origin, (front, *extras), intent)
        self.assertLess(away[0], origin[0])
        self.assertGreaterEqual(dist(away, front), dist(origin, front)+2)
        behind = (126, 78)
        forward = protected_touch(origin, (behind, *extras), intent)
        self.assertGreater(forward[0], origin[0])
        phone = Mock()
        Phone.gesture(phone, Play('first touch', forward, 'space'), origin)
        self.assertEqual(phone.send_touch.call_args.args[0:3], ('move', 470, 690))

    def test_ground_pass_uses_persistent_connection(self):
        phone = Mock()
        Phone.gesture(phone, Play('pass', (180, 72), 'Outlet'), (150, 72))
        phone.send_touch.assert_called_once_with('move', 1760, 762, 2000, 762, 130, 0)
        phone.command.assert_not_called()


if __name__ == '__main__':
    unittest.main()
