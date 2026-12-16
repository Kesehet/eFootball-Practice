"""Run one Exhibition and preserve the decision log and interval screens."""
import argparse
import threading
import time
from pathlib import Path

from PIL import Image
from phone import Drill, Phone


def interval_writer(folder):
    def save(interval, frame):
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(folder / f'{interval}.png')
    return save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'matches')
    parser.add_argument('--solo', action='store_true')
    args = parser.parse_args()
    folder = args.output / time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True)
    print(folder, flush=True)
    stop = threading.Event()
    phone = Phone()

    def log(message):
        line = time.strftime('%H:%M:%S ') + message
        with (folder / 'play.log').open('a', encoding='utf-8') as stream:
            print(line, file=stream)
        print(line, flush=True)

    def monitor():
        check = 0
        while not stop.wait(.6):
            if (folder / 'STOP').exists():
                stop.set()
                return
            try:
                if time.monotonic() >= check:
                    phone.check_game()
                    check = time.monotonic() + 3
                snapshot = phone.latest
                if snapshot and time.monotonic()-snapshot[0] < 1:
                    preview = Image.fromarray(snapshot[1]).resize((780, 360))
                    preview.save(folder / 'next.jpg', quality=90)
                    try:
                        (folder / 'next.jpg').replace(folder / 'live.jpg')
                    except PermissionError:
                        pass
            except Exception as error:
                stop.set()
                log(f'Monitor stopped: {error}')
                return

    worker = threading.Thread(target=monitor, daemon=True)
    try:
        phone.start()
        worker.start()
        drill = Drill(phone, True, log, stop, lambda *_: None, solo=args.solo,
                      on_interval=interval_writer(folder))
        outcome = drill.run()
        log(outcome)
    except KeyboardInterrupt:
        log('Stopped by operator.')
    finally:
        stop.set()
        if worker.is_alive():
            worker.join(6)
        phone.close()


if __name__ == '__main__':
    main()
