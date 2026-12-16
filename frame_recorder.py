"""Bounded native-resolution frame sampler for an offline match."""
from pathlib import Path

from PIL import Image


class FrameRecorder:
    def __init__(self, folder, limit, interval=.2):
        if limit <= 0 or interval <= 0:
            raise ValueError("Frame limit and sampling interval must be positive")
        self.folder = Path(folder)
        self.limit = limit
        self.interval = interval
        self.count = 0
        self.last_stamp = None

    def capture(self, snapshot, now):
        if snapshot is None or self.count >= self.limit:
            return None
        stamp, rgb = snapshot
        if not 0 <= now-stamp < 1:
            return None
        if self.last_stamp is not None and stamp-self.last_stamp < self.interval:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        prefix = f'{self.count:05d}-{stamp:.6f}'
        output = self.folder / f'{prefix}.jpg'
        partial = self.folder / f'{prefix}.tmp'
        Image.fromarray(rgb).save(partial, format='JPEG', quality=95, subsampling=0)
        partial.replace(output)
        self.count += 1
        self.last_stamp = stamp
        return output
