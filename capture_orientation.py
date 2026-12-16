"""Save one manually labelled, selection-marker-aligned gameplay example."""
import argparse
from pathlib import Path

import cv2

from orientation import DIRECTIONS, isolate, selected_crop
from tactics import HEIGHT, WIDTH, selection_cursors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="Full 2340×1080 gameplay screenshot")
    parser.add_argument("direction", choices=DIRECTIONS, help="Body direction in fixed minimap axes")
    parser.add_argument("gallery", type=Path)
    args = parser.parse_args()
    bgr = cv2.imread(str(args.frame))
    if bgr is None or bgr.shape[:2] != (HEIGHT, WIDTH):
        parser.error(f"Expected a readable {WIDTH}×{HEIGHT} screenshot")
    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crop = selected_crop(frame, selection_cursors(frame))
    if crop is None or isolate(crop[0]) is None:
        parser.error("Could not isolate one selected player")
    output = args.gallery / args.direction / f"{args.frame.stem}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        parser.error(f"Example already exists: {output}")
    if not cv2.imwrite(str(output), cv2.cvtColor(crop[0], cv2.COLOR_RGB2BGR)):
        parser.error(f"Could not write {output}")
    print(output)


if __name__ == "__main__":
    main()
