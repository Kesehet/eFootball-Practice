"""Run the VS AI game controller with a full, indexed H.264 audit."""
import os
import sys
from pathlib import Path
from time import monotonic

import match
import match_simple_ai as simple
import phone


class RecordedPipe:
    def __init__(self, source, folder, index, budget=None):
        self.budget = budget
        self.source = source
        self.raw = (folder / f"pitch-{index:03}.h264").open("xb")
        try:
            self.timestamps = (folder / f"pitch-{index:03}.csv").open("x", encoding="utf-8")
        except OSError:
            self.raw.close()
            raise
        self.timestamps.write("monotonic,byte_offset,byte_count\n")
        self.position = 0

    def read1(self, size):
        chunk = self.source.read1(size)
        if chunk and (self.budget is None or len(chunk) <= self.budget[0]):
            if self.budget is not None:
                self.budget[0] -= len(chunk)
            stamp = monotonic()
            self.raw.write(chunk)
            self.timestamps.write(f"{stamp:.6f},{self.position},{len(chunk)}\n")
            self.position += len(chunk)
        elif chunk and self.budget is not None:
            # Never resume after skipping bytes: the indexed stream must remain contiguous.
            self.budget[0] = 0
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        try:
            self.raw.close()
        finally:
            try:
                self.timestamps.close()
            finally:
                self.source.close()


class RecordingPhone(phone.Phone):
    def __init__(self):
        super().__init__()
        self.recording_index = 0
        maximum = int(os.environ.get("EFOOTBALL_AUDIT_MAX_BYTES", "0"))
        self.recording_budget = [maximum] if maximum > 0 else None
        self.audit_dir = Path(os.environ["EFOOTBALL_AUDIT_DIR"])
        self.audit_dir.mkdir(parents=True, exist_ok=False)

    def open_capture(self):
        process = super().open_capture()
        try:
            process.stdout = RecordedPipe(process.stdout, self.audit_dir, self.recording_index, self.recording_budget)
        except OSError:
            process.terminate()
            raise
        self.recording_index += 1
        return process


if __name__ == "__main__":
    phone.read_radar = simple.read
    phone.choose_space_play = simple.choose_ai
    phone.camera_steer_bridge = simple.bridge_camera_steer
    RecordingPhone.gesture = simple.gesture
    match.Phone = RecordingPhone
    match.main()
