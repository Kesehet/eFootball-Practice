import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from frame_recorder import FrameRecorder


class RecorderTests(unittest.TestCase):
    def test_captures_native_size_and_rejects_stale_duplicate_and_over_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            recorder = FrameRecorder(folder, limit=2)
            frame = np.zeros((1080, 2340, 3), np.uint8)
            self.assertIsNone(recorder.capture((2.0, frame), now=3.0))
            sample = recorder.capture((3.0, frame), now=3.01)
            self.assertEqual(sample.name, '00000-3.000000.jpg')
            with Image.open(sample) as saved:
                self.assertEqual(saved.size, (2340, 1080))
            self.assertIsNone(recorder.capture((3.0, frame), now=3.02))
            self.assertIsNone(recorder.capture((3.1, frame), now=3.12))
            self.assertIsNotNone(recorder.capture((3.25, frame), now=3.26))
            self.assertIsNone(recorder.capture((3.50, frame), now=3.51))
            self.assertEqual(len(list(folder.iterdir())), 2)
