"""Run one Exhibition and preserve the decision log and interval screens."""
import argparse
import json
import threading
import time
from pathlib import Path

from PIL import Image
from frame_recorder import FrameRecorder
from phone import Drill, Phone


def interval_writer(folder):
    def save(interval, frame):
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(folder / f'{interval}.png')
    return save


def event_tracer(log):
    """Log perception transitions and dispatched gestures against capture time."""
    previous_state = None
    last_stamp = None

    def trace(event, stamp, radar, play=None, **details):
        nonlocal previous_state, last_stamp
        state = (radar.phase, radar.controls_visible, play.kind if play else None)
        if event == 'state':
            if state == previous_state and last_stamp is not None and stamp-last_stamp < 1:
                return
            previous_state, last_stamp = state, stamp
        log('EVENT '+json.dumps({
            'event': event, 'frame_stamp': round(stamp, 6),
            'phase': state[0], 'visible': state[1], 'play': state[2],
            'team': len(radar.teammates), 'other': len(radar.opponents),
            'carrier': radar.carrier, 'ball': radar.ball, 'selected': radar.selected,
            **details,
        }))

    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'matches')
    parser.add_argument('--solo', action='store_true')
    parser.add_argument('--attack-left', action='store_true',
                        help='Resume open play when the human side already attacks the left goal')
    parser.add_argument('--runtime-seconds', type=int,
                        help='Stop the controller after this many real seconds without ending the match')
    parser.add_argument('--trace', action='store_true',
                        help='Write a sampled perception trace to the local decision log')
    parser.add_argument('--trace-events', action='store_true',
                        help='Log perception changes and submitted gestures with frame timestamps')
    parser.add_argument('--record-frames', action='store_true',
                        help='Save timestamped native-resolution gameplay samples')
    parser.add_argument('--frame-limit', type=int, default=600)
    args = parser.parse_args()
    if args.runtime_seconds is not None and args.runtime_seconds < 1:
        parser.error('--runtime-seconds must be positive')
    if not 1 <= args.frame_limit <= 3000:
        parser.error('--frame-limit must be between 1 and 3000')
    folder = args.output / time.strftime('%Y%m%d-%H%M%S')
    folder.mkdir(parents=True)
    print(folder, flush=True)
    stop = threading.Event()
    phone = Phone()
    recorder = FrameRecorder(folder / 'frames', args.frame_limit) if args.record_frames else None

    def log(message):
        line = time.strftime('%H:%M:%S ') + f'[{time.monotonic():.6f}] ' + message
        with (folder / 'play.log').open('a', encoding='utf-8') as stream:
            print(line, file=stream)
        print(line, flush=True)

    def monitor():
        check = next_preview = 0
        recording = recorder
        while not stop.wait(.05 if recording and recording.count < recording.limit else .6):
            if (folder / 'STOP').exists():
                stop.set()
                return
            try:
                if time.monotonic() >= check:
                    phone.check_game()
                    check = time.monotonic() + 3
                snapshot = phone.latest
                now = time.monotonic()
                if recording:
                    try:
                        recording.capture(snapshot, now)
                    except OSError as error:
                        log(f'Frame recording disabled: {error}')
                        recording = None
                if snapshot and now >= next_preview and now-snapshot[0] < 1:
                    next_preview = now + .6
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

    last_trace = 0
    def update(radar, play):
        nonlocal last_trace
        now = time.monotonic()
        if not args.trace or now-last_trace < 1:
            return
        last_trace = now
        log('TRACE '+json.dumps({
            'phase': radar.phase, 'visible': radar.controls_visible,
            'team': len(radar.teammates), 'other': len(radar.opponents),
            'carrier': radar.carrier, 'ball': radar.ball, 'selected': radar.selected,
            'pending': play.kind if play else None,
        }))

    trace = event_tracer(log)
    trace_enabled = args.trace_events

    def trace_if_enabled(*args, **kwargs):
        nonlocal trace_enabled
        if trace_enabled:
            try:
                trace(*args, **kwargs)
            except OSError:
                # Diagnostic output should not interrupt game control.
                trace_enabled = False

    worker = threading.Thread(target=monitor, daemon=True)
    deadline = (threading.Timer(args.runtime_seconds, stop.set)
                if args.runtime_seconds is not None else None)
    try:
        phone.start()
        worker.start()
        if deadline:
            deadline.daemon = True
            deadline.start()
        drill = Drill(phone, not args.attack_left, log, stop, update, solo=args.solo,
                      on_interval=interval_writer(folder),
                      on_trace=trace_if_enabled if args.trace_events else None)
        outcome = drill.run()
        log(outcome)
    except KeyboardInterrupt:
        log('Stopped by operator.')
    finally:
        if deadline:
            deadline.cancel()
        stop.set()
        if worker.is_alive():
            worker.join(6)
        phone.close()


if __name__ == '__main__':
    main()
