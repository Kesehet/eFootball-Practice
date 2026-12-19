"""Pixel-to-touch regression tests. Fixtures are synthetic, not match footage."""
import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from orientation import (AppearanceGallery, DIRECTIONS, Orientation, OrientationTrack,
                         descriptor, facing_cursors, isolate, observe, selected_crop)
from phone import Drill
from space_play import PASS_KINDS, choose_space_play
from tactics import HEIGHT, WIDTH, Radar, selection_cursors


COLORS = {"E": (255, 20, 20), "W": (20, 25, 255), "other": (245, 245, 245)}
CURSOR = (600, 190)
ORIGIN = (140, 77)
OUTLET = (175, 77)


def frame_for(direction):
    frame = np.full((HEIGHT, WIDTH, 3), (45, 140, 40), dtype=np.uint8)
    x, y = CURSOR
    cv2.fillConvexPoly(frame, np.array(((x-11, y-7), (x+11, y-7), (x, y+14))), (8, 232, 246))
    # The fixture represents labelled appearance, not inference from motion.
    frame[y+27:y+93, x-10:x+11] = COLORS[direction]
    return frame


def gallery_and_frames():
    frames = {direction: frame_for(direction) for direction in COLORS}
    samples = []
    for direction in DIRECTIONS:
        frame = frames[direction if direction in COLORS else "other"]
        crop, _, _ = selected_crop(frame, selection_cursors(frame))
        samples.append((direction, descriptor(*isolate(crop)[:2])))
    return AppearanceGallery(samples), frames


class OrientationTests(unittest.TestCase):
    def test_real_pixels_distinguish_opposite_facings_without_motion(self):
        gallery, frames = gallery_and_frames()
        for direction in ("E", "W"):
            frame = frames[direction]
            result = observe(frame, selection_cursors(frame), classifier=gallery, timestamp=1)
            self.assertEqual(result.direction, direction)
            self.assertTrue(result.visually_confirmed)
            self.assertIsNotNone(result.bbox)
            self.assertEqual(result.timestamp, 1)

    def test_indistinguishable_evidence_and_missing_marker_are_unknown(self):
        gallery, frames = gallery_and_frames()
        frame = frames["other"]
        self.assertFalse(observe(frame, selection_cursors(frame), classifier=gallery).visually_confirmed)
        self.assertFalse(observe(frames["E"], [], classifier=gallery).visually_confirmed)
        self.assertFalse(observe(frames["E"], [CURSOR, (900, 222)], classifier=gallery).visually_confirmed)

    def test_facing_cursor_rejects_pitchside_cyan_and_ambiguous_triangles(self):
        gallery, frames = gallery_and_frames()
        frame = frames["E"].copy()
        cyan = (8, 232, 246)
        # A light-emitting advertising shape flares downward; the arrow narrows.
        cv2.fillConvexPoly(frame, np.array(((900, 173), (886, 195), (914, 195))), cyan)
        self.assertEqual(len(tuple(selection_cursors(frame))), 2)
        self.assertEqual(observe(frame, facing_cursors(frame), classifier=gallery).direction, "E")
        cv2.fillConvexPoly(frame, np.array(((989, 193), (1011, 193), (1000, 214))), cyan)
        self.assertFalse(observe(frame, facing_cursors(frame), classifier=gallery).visually_confirmed)

    def test_tracker_rejects_switch_stale_frame_and_occlusion(self):
        obs = Orientation("E", .99, 1, CURSOR, (580, 215, 620, 275))
        track = OrientationTrack()
        self.assertFalse(track.update(obs, ORIGIN).visually_confirmed)
        confirmed = track.update(replace(obs, timestamp=1.04), ORIGIN)
        self.assertTrue(confirmed.visually_confirmed)
        switched = track.update(replace(obs, timestamp=1.08), (160, 77))
        self.assertFalse(switched.visually_confirmed)
        self.assertNotEqual(confirmed.track_id, switched.track_id)
        self.assertFalse(track.update(replace(obs, timestamp=1.4), (160, 77)).visually_confirmed)
        self.assertFalse(track.update(Orientation(timestamp=1.42), (160, 77)).visually_confirmed)
        self.assertFalse(track.update(replace(obs, timestamp=1.46), (160, 77)).visually_confirmed)

    def test_visual_alignment_overrides_displacement_but_not_lane_safety(self):
        state = Radar((OUTLET,), ((194, 22), (251, 80)), ORIGIN, True, ORIGIN, ORIGIN,
                      'own', heading=(-1, 0))
        flags = dict(allow_carry=False, allow_run=False, require_visual=True)
        east = Orientation("E", .95)
        self.assertEqual(choose_space_play(state, visual=east, **flags).kind, "pass")
        self.assertIsNone(choose_space_play(replace(state, heading=(1, 0)), **flags))
        self.assertIsNone(choose_space_play(state, visual=Orientation("W", .95), **flags))
        blocked = replace(state, opponents=((159, 77), (174, 77), *state.opponents))
        self.assertIsNone(choose_space_play(blocked, visual=east, **flags))

    def test_visual_pass_previews_a_safe_turn_but_not_a_turn_into_the_press(self):
        state = Radar((OUTLET,), ((194, 22), (251, 80)), ORIGIN, True, ORIGIN, ORIGIN,
                      'own', heading=(1, 0))
        flags = dict(allow_run=False, require_visual=True, visual=Orientation("W", .95))
        self.assertEqual(choose_space_play(state, **flags).kind, 'turn')
        pressing = replace(state, opponents=((146, 78), *state.opponents))
        play = choose_space_play(pressing, **flags)
        self.assertNotIn(play.kind if play else None, PASS_KINDS | {'turn'})

    def test_required_facing_refuses_to_start_without_real_calibration(self):
        with patch.dict('os.environ', {'EFOOTBALL_REQUIRE_VISUAL_PASS':'1',
                                       'EFOOTBALL_ORIENTATION_GALLERY':''}):
            with self.assertRaisesRegex(ValueError, 'calibrated'):
                Drill(Mock(), True, Mock(), threading.Event(), Mock())

    def test_live_loop_turns_then_uses_fresh_appearance_to_release(self):
        gallery, frames = gallery_and_frames()
        state = Radar((OUTLET,), ((194, 22), (251, 80)), ORIGIN, True, ORIGIN, ORIGIN, 'own')
        stop = threading.Event()
        commands = []
        turned = 0

        class Feed:
            error = None
            fallback_until = 0
            start_touch = Mock()

            @property
            def latest(self):
                stamp = time.monotonic()
                return stamp, frames["E" if turned and stamp-turned > .09 else "W"]

            def gesture(self, play, origin, **kwargs):
                nonlocal turned
                commands.append(play.kind)
                if play.kind == "turn":
                    turned = time.monotonic()
                elif play.kind in PASS_KINDS:
                    stop.set()

        guard = threading.Timer(2, stop.set)
        guard.start()
        try:
            with patch('phone.read_radar', return_value=state), patch('phone.read_set_piece', return_value=None), \
                 patch('phone.match_hud_direction', return_value=None), \
                 patch('phone.match_scoreboard_visible', return_value=False):
                Drill(Feed(), True, Mock(), stop, Mock(), allow_feint=False,
                      orientation_gallery=gallery).run()
        finally:
            guard.cancel()
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0], "turn")
        self.assertIn(commands[1], PASS_KINDS)
