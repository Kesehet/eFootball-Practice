"""Read the selected player's visible name using fixture-specific, labelled templates."""

from pathlib import Path

import cv2
import numpy as np


RUN_ROLES = frozenset(('midfielder', 'forward'))


def name_band(frame, x, y):
    if x < 140 or x + 140 > frame.shape[1] or not 60 <= y < frame.shape[0]:
        return None
    patch = frame[y-62:y-25, x-138:x+139]
    grey = patch.min(axis=2)
    neutral = np.ptp(patch, axis=2) <= 49
    return np.where(neutral, np.clip((grey.astype(np.float32)-145)/65, 0, 1), 0).astype(np.float32)


class RoleGallery:
    def __init__(self, templates):
        self.templates = tuple(templates)

    @classmethod
    def load(cls, directory):
        templates = []
        for file in sorted(Path(directory).glob('*/*.png')):
            role = file.parent.name
            if role not in RUN_ROLES | {'defender', 'keeper', 'unknown'}:
                continue
            image = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if image is not None and image.shape[0] >= 10 and image.shape[1] >= 45:
                templates.append((file.stem.split('__')[0], role, image.astype(np.float32)/255))
        return cls(templates)

    def identify(self, frame, cursors):
        # Once more than one screen cursor is plausible, do not guess who has the ball.
        # Exclude crowd/ad-strip cyan above the field and bottom HUD below it.
        cursors = tuple((x, y) for x, y in cursors if 145 <= x <= 2195 and 300 <= y <= 810)
        if len(cursors) != 1:
            return None
        band = name_band(frame, *cursors[0])
        if band is None:
            return None
        scores = {}
        for name, role, template in self.templates:
            h, w = template.shape
            if h > band.shape[0] or w > band.shape[1]:
                continue
            result = cv2.matchTemplate(band, template, cv2.TM_CCOEFF_NORMED)
            # A name must be centered over the selected-player marker.
            center = (band.shape[1]-w)//2
            score = float(result[:, max(0, center-10):center+11].max())
            scores[name, role] = max(score, scores.get((name, role), -1))
        ranked = sorted(((score, name, role) for (name, role), score in scores.items()), reverse=True)
        if not ranked or ranked[0][0] < .77 or (len(ranked)>1 and ranked[0][0]-ranked[1][0] < .10):
            return None
        _, name, role = ranked[0]
        return name, role
