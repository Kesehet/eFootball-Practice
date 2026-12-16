"""Visual observations of the selected player, separate from radar motion.

A silhouette alone cannot reliably distinguish front from back. Until a
calibrated classifier is supplied, facing remains UNKNOWN.
"""
from dataclasses import dataclass
from math import atan2, pi
from time import monotonic

import cv2
import numpy as np

DIRECTIONS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


@dataclass(frozen=True)
class Orientation:
    direction: str = "UNKNOWN"
    confidence: float = 0.0
    timestamp: float = 0.0
    cursor: tuple[int, int] | None = None


def observe(frame, cursors, *, classifier=None, timestamp=None):
    """Extract a selected-player RGB crop and foreground mask.

    Classifier contract: (crop, mask) -> (direction, confidence).
    Coordinates are screen-relative; no pitch transform is implied.
    """
    stamp = monotonic() if timestamp is None else timestamp
    unknown = Orientation(timestamp=stamp)
    points = tuple(cursors)
    if len(points) != 1 or frame.ndim != 3 or frame.shape[2] != 3:
        return unknown
    x, y = map(int, points[0])
    h, w = frame.shape[:2]
    if x < 48 or x + 49 > w or y < 0 or y + 130 > h:
        return unknown
    crop = frame[y+12:y+130, x-48:x+49].copy()
    r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
    grass = (g > r+13) & (g > b+18)
    mask = (~grass).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    unknown = Orientation(timestamp=stamp, cursor=(x, y))
    if classifier is None or not .03 <= mask.mean() <= .65:
        return unknown
    direction, confidence = classifier(crop, mask)
    if direction not in DIRECTIONS or not .7 <= confidence <= 1.0:
        return unknown
    return Orientation(direction, float(confidence), stamp, (x, y))
