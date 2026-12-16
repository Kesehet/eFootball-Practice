"""Measure appearance matching on labelled crops from different matches."""
import argparse
import json
from collections import Counter
from time import perf_counter

import cv2
import numpy as np

from orientation import AppearanceGallery, DIRECTIONS, isolate


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("held_out", type=Path)
    args = parser.parse_args()
    if args.gallery.resolve() == args.held_out.resolve():
        parser.error("Use held-out recordings, not the training gallery")
    gallery = AppearanceGallery.load(args.gallery)
    matrix, times = Counter(), []
    for truth in (*DIRECTIONS, "UNKNOWN"):
        for path in sorted((args.held_out/truth).glob("*.png")):
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (118, 97):
                parser.error(f"Not a 97×118 orientation crop: {path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            start = perf_counter()
            body = isolate(rgb)
            prediction = gallery(*body[:2])[0] if body else "UNKNOWN"
            times.append((perf_counter()-start)*1000)
            matrix[truth, prediction] += 1
    labelled = sum(n for (truth, _), n in matrix.items() if truth != "UNKNOWN")
    if not labelled:
        parser.error("No labelled direction examples in the held-out set")
    emitted = sum(n for (truth, predicted), n in matrix.items()
                  if truth != "UNKNOWN" and predicted != "UNKNOWN")
    correct = sum(matrix[d, d] for d in DIRECTIONS)
    print(json.dumps({
        "labelled": labelled,
        "coverage": emitted/labelled,
        "accuracy_when_labelled_and_emitted": correct/emitted if emitted else None,
        "accuracy_counting_abstentions_as_misses": correct/labelled,
        "false_confirmations_on_unknown": sum(matrix["UNKNOWN", d] for d in DIRECTIONS),
        "unknown_examples": sum(matrix["UNKNOWN", d] for d in (*DIRECTIONS, "UNKNOWN")),
        "crop_inference_p95_ms": float(np.percentile(times, 95)),
        "confusion": {d: {p: matrix[d, p] for p in (*DIRECTIONS, "UNKNOWN")}
                      for d in (*DIRECTIONS, "UNKNOWN")},
    }, indent=2))


if __name__ == "__main__":
    main()
