"""Offline checks for Exhibition controls and tracking."""
import unittest
from math import dist
from unittest.mock import Mock, patch
import threading
import time

import cv2
import numpy as np

from phone import Phone, Drill
from space_play import choose_space_play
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

    def test_ground_pass_uses_persistent_connection(self):
        phone = Mock()
        Phone.gesture(phone, Play('pass', (180, 72), 'Outlet'), (150, 72))
        phone.send_touch.assert_called_once_with('move', 1760, 762, 2000, 762, 130, 0)
        phone.command.assert_not_called()


if __name__ == '__main__':
    unittest.main()
