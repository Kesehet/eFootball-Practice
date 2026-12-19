"""Selected-player appearance matching for a setup-specific pitch-axis gallery."""
from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path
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
    bbox: tuple[int, int, int, int] | None = None
    track_id: int | None = None

    @property
    def angle(self):
        return 45 * DIRECTIONS.index(self.direction) if self.direction in DIRECTIONS else None

    @property
    def vector(self):
        angle = self.angle
        return (cos(radians(angle)), sin(radians(angle))) if angle is not None else None

    @property
    def visually_confirmed(self):
        return self.angle is not None

    @property
    def method(self):
        return "appearance gallery" if self.visually_confirmed else "unknown"


def facing_cursors(frame):
    """Find the selected player arrow, not cyan pitch-side LED shapes."""
    r, g, b = frame[145:861, 100:2240].transpose(2, 0, 1)
    mask = (r < 45) & (g > 206) & (b > 221)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i, ((x, y, w, h, area), (cx, cy)) in enumerate(zip(stats[1:], centers[1:]), 1):
        if not (13 <= w <= 32 and 12 <= h <= 31 and .37 <= area/(w*h) <= .76):
            continue
        rows = (labels[y:y+h, x:x+w] == i).sum(axis=1)/w
        k = h//3
        top, middle, tip = rows[:k].mean(), rows[k:-k].mean(), rows[-k:].mean()
        if top >= .68 and .36 <= middle <= .78 and .12 <= tip <= .44 and top-middle >= .10 and middle-tip >= .12:
            yield round(cx+100), round(cy+145)


def selected_crop(frame, cursors):
    points = tuple(cursors)
    if len(points) != 1 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    x, y = map(int, points[0])
    h, w = frame.shape[:2]
    if x < 48 or x + 49 > w or y < 0 or y + 130 > h:
        return None
    return frame[y+12:y+130, x-48:x+49], (x, y), (x-48, y+12)


def isolate(crop):
    """Find the foreground body immediately beneath the selection marker."""
    r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
    grass = (g > r+13) & (g > b+18)
    mask = cv2.morphologyEx((~grass).astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i, ((x, y, w, h, area), (cx, _)) in enumerate(zip(stats[1:], centers[1:]), 1):
        if 4 <= w <= 70 and 24 <= h <= 112 and 90 <= area and abs(cx-48) <= 21 and y <= 64:
            candidates.append((i, x, y, w, h))
    if len(candidates) != 1:
        return None
    i, x, y, w, h = candidates[0]
    if x == 0 or x+w == crop.shape[1] or y+h == crop.shape[0]:
        return None
    box = (x, y, x+w, y+h)
    return crop[y:y+h, x:x+w], labels[y:y+h, x:x+w] == i, box


def descriptor(body, mask):
    """Retain foreground shape and colour pattern (jersey, head and boots)."""
    h, w = body.shape[:2]
    width = max(1, round(36*w/h))
    if width > 46:
        return None
    inset = (48-width)//2
    fg = mask.astype(np.float32)
    channels = np.dstack((body.astype(np.float32)/255*fg[..., None], fg))
    data = np.zeros((36, 48, 4), dtype=np.float32)
    data[:, inset:inset+width] = cv2.resize(channels, (width, 36), interpolation=cv2.INTER_AREA)
    vector = data.ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


class AppearanceGallery:
    """Nearest visual exemplars with a floor and a competing-direction margin.

    Labels are in fixed minimap coordinates, not the current attacking direction
    and not screen angles. Use one camera/zoom and kit pairing per gallery.
    Match scores are not calibrated probabilities.
    """

    def __init__(self, samples):
        directions = set(direction for direction, _ in samples)
        if directions != set(DIRECTIONS):
            raise ValueError("The orientation gallery needs usable examples of all eight directions")
        self.labels = tuple(direction for direction, _ in samples)
        self.vectors = np.asarray([vector for _, vector in samples], dtype=np.float32)

    @classmethod
    def load(cls, root):
        samples = []
        for direction in DIRECTIONS:
            for path in sorted((Path(root)/direction).glob("*.png")):
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (118, 97):
                    raise ValueError(f"Not a 97×118 orientation crop: {path}")
                player = isolate(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if player is None:
                    raise ValueError(f"Could not isolate one player: {path}")
                vector = descriptor(*player[:2])
                if vector is None:
                    raise ValueError(f"Player silhouette too wide: {path}")
                samples.append((direction, vector))
        return cls(samples)

    def __call__(self, body, mask):
        vector = descriptor(body, mask)
        if vector is None:
            return "UNKNOWN", 0.0
        scores = self.vectors @ vector
        best = int(np.argmax(scores))
        label, score = self.labels[best], float(scores[best])
        rival = max(float(value) for value, other in zip(scores, self.labels) if other != label)
        if score < .90 or score-rival < .035:
            return "UNKNOWN", 0.0
        return label, min(1.0, score)


def observe(frame, cursors, *, classifier=None, timestamp=None):
    stamp = monotonic() if timestamp is None else timestamp
    selected = selected_crop(frame, cursors)
    if selected is None:
        return Orientation(timestamp=stamp)
    crop, cursor, (left, top) = selected
    body = isolate(crop)
    if body is None:
        return Orientation(timestamp=stamp, cursor=cursor)
    image, mask, (x1, y1, x2, y2) = body
    bbox = (left+x1, top+y1, left+x2, top+y2)
    unknown = Orientation(timestamp=stamp, cursor=cursor, bbox=bbox)
    if classifier is None:
        return unknown
    direction, confidence = classifier(image, mask)
    if direction not in DIRECTIONS or not .7 <= confidence <= 1.0:
        return unknown
    return Orientation(direction, float(confidence), stamp, cursor, bbox)


class OrientationTrack:
    """Require two fresh consistent frames; never reuse evidence across a gap."""

    def __init__(self):
        self.previous = None
        self.track_id = 0

    def reset(self):
        self.previous = None

    def update(self, observation, selected):
        from dataclasses import replace
        from math import dist

        before = self.previous
        if selected is None or observation.cursor is None or observation.bbox is None:
            self.reset()
            return replace(observation, direction="UNKNOWN", confidence=0.0)
        continuous = (before and 0 < observation.timestamp-before[0].timestamp <= .16
                      and dist(observation.cursor, before[0].cursor) <= 45
                      and dist(selected, before[1]) <= 7)
        if not continuous:
            self.track_id += 1
        self.previous = (observation, selected)
        if continuous and observation.direction == before[0].direction:
            return replace(observation, track_id=self.track_id)
        return replace(observation, direction="UNKNOWN", confidence=0.0, track_id=self.track_id)
