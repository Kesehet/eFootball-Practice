from concurrent.futures import ThreadPoolExecutor
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from dataclasses import dataclass, replace
from math import dist, hypot

import av
import numpy as np

from orientation import AppearanceGallery, OrientationTrack, observe
from solo import choose_solo_play
from space_model import GROUND_RELEASE, THROUGH_RELEASE
from space_play import PASS_KINDS, choose_space_play, visually_aligned
from tactics import (PITCH_H, PITCH_W, Play, Reception, ball_visible_at_feet, choose_defense,
                     defending_corner,
                     estimate_heading, infer_kickoff_direction, kickoff_outlet, kickoff_shape,
                     match_hud_direction, match_interval, match_scoreboard_visible, read_radar,
                     read_set_piece, replay_banner, selection_cursors, throw_in)


GAME = 'jp.konami.pesam/'


def find_adb():
    candidate = Path(os.environ.get('LOCALAPPDATA', '.')) / 'Android/Sdk/platform-tools/adb.exe'
    adb = shutil.which('adb') or (str(candidate) if candidate.is_file() else None)
    if not adb:
        raise RuntimeError('ADB was not found. Install Android SDK Platform-Tools or add adb to PATH.')
    return adb


class Phone:
    capture_seconds = 180

    def __init__(self):
        self.adb = [find_adb(), '-d']
        self.process = None
        self.latest = None
        self.stalled_capture = None
        self.error = None
        self.closed = threading.Event()
        self.touch = None
        self.touch_answers = queue.Queue()
        self.fallback_until = 0
        self.hud_offset = 0

    def command(self, *args):
        result = subprocess.run([*self.adb, *args], capture_output=True, text=True,
                                timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip() or 'ADB command failed.')
        return result.stdout

    def check_game(self):
        activities = self.command('shell', 'dumpsys', 'activity', 'activities')
        if not any(GAME in line and ('ResumedActivity' in line or 'mResumedActivity' in line)
                   for line in activities.splitlines()):
            raise RuntimeError('Open eFootball practice on the connected phone.')

    def start(self):
        self.check_game()
        displays = self.command('shell', 'dumpsys', 'window', 'displays')
        cutout = re.search(r'mDisplayCutout=.*?insets=Rect\((\d+), \d+ - (\d+),', displays)
        if cutout:
            left, right = map(int, cutout.groups())
            self.hud_offset = (left-right)//2
        self.process = self.open_capture()
        threading.Thread(target=self.decode, daemon=True).start()
        threading.Thread(target=self.watch_capture, daemon=True).start()

    def watch_capture(self):
        previous = None
        while not self.closed.wait(1):
            process = self.process
            if self.error:
                return
            if process is not previous:
                previous = process
                started = time.monotonic()
            snapshot = self.latest
            last = snapshot[0] if snapshot else started
            if time.monotonic()-max(started, last) > 5 and process.poll() is None:
                self.stalled_capture = process
                process.terminate()

    def open_capture(self):
        return subprocess.Popen(
            [*self.adb, 'exec-out', 'screenrecord', '--size', '2340x1080', '--bit-rate', '16000000',
             '--time-limit', str(self.capture_seconds), '--output-format=h264', '-'], stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)

    def start_touch(self):
        if self.touch is not None and self.touch.poll() is None:
            return
        local = Path(__file__).with_name('practice-touch.jar')
        remote = '/data/local/tmp/efootball-practice-touch.jar'
        self.command('push', str(local), remote)
        self.touch = subprocess.Popen([*self.adb, 'shell', '-T',
                                       f'CLASSPATH={remote} app_process / PracticeTouch'],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, bufsize=1, creationflags=subprocess.CREATE_NO_WINDOW)
        self.touch_answers = queue.Queue()
        threading.Thread(target=self.read_touch_answers, args=(self.touch, self.touch_answers), daemon=True).start()
        self.send_touch('ping')

    @staticmethod
    def read_touch_answers(process, answers):
        try:
            for line in process.stdout:
                answers.put(line.strip())
        finally:
            answers.put('Android touch process disconnected.')

    def send_touch(self, *args):
        if args != ('ping',) and time.monotonic() < self.fallback_until:
            if args[0] == 'passrun':
                self.command('shell', 'input', 'swipe', '1760', '762', str(args[1]), str(args[2]), '130')
                return
            if args[0] in ('double', 'placed'):
                self.command('shell', 'input tap 1760 762; input tap 1760 762')
                return
            kind, x, y, tx, ty, travel, hold, *_ = args
            self.command('shell', 'input', 'swipe', str(x), str(y), str(tx), str(ty), str(max(travel, hold, 50)))
            return
        try:
            self.touch.stdin.write(' '.join(str(value) for value in args)+'\n')
            self.touch.stdin.flush()
            response = self.touch_answers.get(timeout=3)
        except (OSError, queue.Empty) as failure:
            self.touch.terminate()
            raise RuntimeError('Android did not acknowledge the touch gesture.') from failure
        if response != 'OK':
            raise RuntimeError(response)

    def recover_touch(self):
        self.fallback_until = time.monotonic()+6
        try:
            self.command('shell', 'input', 'motionevent', 'CANCEL', '470', '690')
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        if self.touch is None or self.touch.poll() is not None:
            self.start_touch()

    def decode(self):
        try:
            while not self.closed.is_set():
                process = self.process
                started = time.monotonic()
                decoder = av.CodecContext.create('h264', 'r')
                decoder.thread_count = 1
                with process.stdout:
                    while not self.closed.is_set() and (chunk := process.stdout.read1(32768)):
                        for packet in decoder.parse(chunk):
                            for video_frame in decoder.decode(packet):
                                frame = video_frame.to_ndarray(format='rgb24')
                                if self.hud_offset:
                                    frame = np.roll(frame, -self.hud_offset, axis=1)
                                self.latest = (time.monotonic(), frame)
                if self.closed.is_set():
                    return
                code = process.wait()
                if self.stalled_capture is process:
                    self.stalled_capture = None
                    self.latest = None
                elif code or self.latest is None or time.monotonic()-started < self.capture_seconds-2:
                    self.error = 'The phone video stream ended. Reconnect and try again.'
                    return
                self.process = self.open_capture()
                if self.closed.is_set():
                    self.process.terminate()
        except (av.FFmpegError, OSError, ValueError) as exc:
            if not self.closed.is_set():
                self.error = f'Phone video stopped: {exc}'

    def close(self):
        self.closed.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        if self.touch is not None and self.touch.poll() is None:
            try:
                self.touch.stdin.close()
            except OSError:
                self.touch.terminate()

    def restart(self, piece, attempt):
        if piece.kind == 'goal kick':
            end = (1745, 605) if attempt == 1 else (1480, 490)
            self.send_touch('move', 1480, 748, *end, 162, 0)
        elif piece.kind == 'corner':
            end_x = 1730 if piece.ball[1] < PITCH_H/2 else 1900
            self.send_touch('move', 1810, 770, end_x, 555, 190, 0)
        elif piece.kind == 'penalty or central free kick':
            self.send_touch('move', 1740, 760, 1830, 520, 156, 0)
        else:
            self.send_touch('move', 1770, 760, 1760, 535, 175, 0)

    def gesture(self, play, origin, *, hunt_ball=False):
        if play.kind == 'shoot' and abs(play.target[1]-PITCH_H/2) >= 4:
            dx, dy = play.target[0]-origin[0], play.target[1]-origin[1]
            length = hypot(dx,dy)
            self.send_touch('placed', 1760, 738, round(1760+dx*208/length), round(738+dy*208/length), 111, 0)
            return
        if play.kind in ('shoot', 'clear'):
            self.send_touch('double', 1760, 762, 1760, 762, 0, 32)
            return
        if play.kind == 'press':
            self.send_touch('move', 1760, 762, 1760, 762, 0, 360 if hunt_ball else 230)
            return
        if play.kind == 'switch':
            self.send_touch('move', 1760, 762, 1760, 762, 0, 34)
            return
        dx, dy = play.target[0]-origin[0], play.target[1]-origin[1]
        length = hypot(dx, dy)
        if play.kind == 'lofted pass':
            x, y = 1760, 735
            self.send_touch('pull', x, y, round(x+dx*218/length), round(y+dy*218/length), 138, 0)
            return
        if play.kind == 'through ball':
            x, y = 1760, 735
            end_x, end_y = round(x+dx*220/length), round(y+dy*220/length)
            self.send_touch('move', x, y, end_x, end_y, 370, 400)
            return
        if play.kind in ('feint', 'solo double touch', 'solo marseille turn'):
            end_x = round(470 + dx*155/length)
            end_y = round(690 + dy*155/length)
            self.send_touch('feint', 470, 690, end_x, end_y, 105, 0)
            return
        if play.kind == 'pass and go':
            rx, ry = play.run_to[0]-origin[0], play.run_to[1]-origin[1]
            run_length = hypot(rx, ry)
            self.send_touch('passrun', round(1760+dx*225/length), round(762+dy*225/length),
                            round(470+rx*148/run_length), round(690+ry*148/run_length))
            return
        if play.kind in ('cover', 'recover', 'intercept', 'match-up'):
            x, y, radius, travel, hold = 470, 690, 185, 55, 145
            if hunt_ball and play.kind == 'recover' and length >= 13:
                radius, travel, hold = 305, 72, 365
            elif play.dash and play.kind in ('cover', 'recover') and length >= 15:
                # Touch & Flick defensive dash uses a full left-side slide,
                # not simultaneous right-side match-up pressure.
                radius, travel, hold = 305, 72, 225
            if play.lane and length < 14:
                hold = max(30, round(20*length-25))
        elif play.kind == 'turn':
            x, y, radius, travel, hold = 470, 690, 92, 115, 135
        elif play.kind == 'solo sprint':
            x, y, radius, travel, hold = 470, 690, 190, 76, 540
        elif play.kind == 'solo carry':
            # A short escape needs a light touch and an early chance to redirect.
            if length <= 11:
                x, y, radius, travel, hold = 470, 690, 134, 52, 142
            else:
                x, y, radius, travel, hold = 470, 690, 180, 70, 305
        elif play.kind == 'solo finesse':
            x, y, radius, travel, hold = 470, 690, 112, 80, 0
        elif play.kind == 'solo sharp touch':
            x, y, radius, travel, hold = 470, 690, 210, 82, 36
        elif play.kind == 'sprint':
            x, y, radius, travel, hold = 470, 690, 160, 85, 525
        elif play.kind == 'carry':
            x, y, radius, travel, hold = 470, 690, 160, 88, 595
        else:
            end_x, end_y = round(1760+dx*240/length), round(762+dy*240/length)
            self.send_touch('move', 1760, 762, end_x, end_y, 130, 0)
            return
        end_x, end_y = round(x + dx*radius/length), round(y + dy*radius/length)
        if play.direction:
            self.send_touch('curve', x, y, end_x, end_y, 205, hold-65,
                            round(x+play.direction[0]*radius), round(y+play.direction[1]*radius))
        else:
            kind = 'sharp_touch' if play.kind in ('solo sharp touch', 'solo sprint') else (
                'dual' if play.kind in ('match-up', 'sprint') else 'move')
            self.send_touch(kind, x, y, end_x, end_y, travel, hold)

    def practice_gesture(self, play, origin, attack_right):
        if time.monotonic() < self.fallback_until:
            raise RuntimeError('Android touch is recovering. Wait a few seconds before trying the move again.')
        dx, dy = play.target[0]-origin[0], play.target[1]-origin[1]
        length = hypot(dx, dy)
        x_axis, y_axis = (dx/length,dy/length) if length > 1 else (1 if attack_right else -1, 0)
        facing = 1 if attack_right else -1
        right = (1760, 735)
        left = (470, 690)

        def end(anchor, radius, direction=(x_axis,y_axis)):
            return tuple(round(value+axis*radius) for value,axis in zip(anchor,direction))

        def stroke(kind, anchor, radius, travel, hold, direction=(x_axis,y_axis)):
            self.send_touch(kind, *anchor, *end(anchor,radius,direction), travel, hold)

        command = play.kind
        mapped = {'Dribble':'carry', 'Dash dribble':'sprint', 'Pressure':'press', 'Match-up':'match-up',
                  'Switch player':'switch', 'Clearance':'clear',
                  'Ground pass':'pass', 'Ground cross':'pass', 'Pass and go':'pass and go'}
        if command in mapped:
            self.gesture(replace(play,kind=mapped[command]), origin)
        elif command == 'Through ball':
            self.gesture(replace(play,kind='through ball'), origin)
        elif command == 'Normal shot':
            stroke('double', right, 0, 0, 45)
        elif command in ('Lofted pass','Lofted through ball','Lofted cross','Stunning cross','Pass and crossover'):
            hold = 390 if command == 'Lofted through ball' else 0
            if command == 'Pass and crossover':
                self.send_touch('crossrun', *end(right,215), *end(left,151,(facing,.5)))
            else:
                prefix = 'stunning_pull' if command == 'Stunning cross' else 'pull'
                stroke(prefix, right, 218, 138, hold)
        elif command in ('Stunning ground pass','Stunning through ball'):
            stroke('stunning', right, 218, 140, 390 if command == 'Stunning through ball' else 0)
        elif command in ('Controlled shot','Chip shot','Stunning shot'):
            kind = {'Controlled shot':'placed', 'Chip shot':'chip', 'Stunning shot':'stunning_shot'}[command]
            stroke(kind, right, 205, 113, 0)
        elif command in ('Shot feint','Double Touch','Marseille turn','Draw and open','Draw and close',
                         'Flip flap','Step-over','Chop turn'):
            lateral = -1 if y_axis <= 0 else 1
            if command == 'Chop turn':
                stroke('left_tap', left, 155, 102, 0, (0,lateral))
            elif command in ('Draw and open','Draw and close','Flip flap','Step-over'):
                first, final = {
                    'Draw and open': ((-facing,0), (0,lateral)),
                    'Draw and close': ((-facing,0), (facing,0)),
                    'Flip flap': ((facing,.707*lateral), (.707*facing,-.707*lateral)),
                    'Step-over': ((facing,0), (-.707*facing,.707*lateral)),
                }[command]
                self.send_touch('feint_bend', *left, *end(left,146,final), 155, 0, *end(left,175,first))
            else:
                feint_direction = (0,lateral) if command == 'Marseille turn' else (facing,0)
                stroke('feint', left, 155, 105, 0, feint_direction if command != 'Shot feint' else (x_axis,y_axis))
        elif command in ('Scissors','Body feint'):
            lateral = -1 if y_axis <= 0 else 1
            arc = facing if command == 'Scissors' else -facing
            self.send_touch('curve', *end(left,105,(0,-lateral)), *end(left,105,(0,lateral)),
                            150, 0, *end(left,190,(arc,0)))
        elif command == 'Rainbow flick':
            stroke('rainbow', left, 0, 0, 32)
        elif command in ('Stop dribble','Shoulder charge'):
            stroke('double', left, 0, 0, 45)
        elif command == 'Shield':
            stroke('shield', left, 0, 0, 55)
        elif command == 'Finesse dribble':
            stroke('move', left, 100, 105, 0)
        elif command == 'Sharp touch':
            stroke('sharp_touch', left, 225, 82, 36)
        elif command == 'Slide tackle':
            stroke('move', right, 175, 105, 0)
        elif command == 'Team press':
            stroke('team_press', right, 155, 90, 120)
        else:
            raise ValueError(f'Unknown practice command: {command}')


def progress_toward(origin, target, current):
    if current is None:
        return 0.0
    dx, dy = target[0]-origin[0], target[1]-origin[1]
    length = hypot(dx, dy)
    if not length:
        return 0.0
    return ((current[0]-origin[0])*dx + (current[1]-origin[1])*dy)/length


def kickoff_in_flight(origin, target, radar):
    if radar.phase != 'loose' or radar.ball is None or radar.selected is None:
        return False
    distance = dist(origin, target)
    forward = progress_toward(origin, target, radar.ball)
    cross_track = abs((radar.ball[0]-origin[0])*(target[1]-origin[1])
                      - (radar.ball[1]-origin[1])*(target[0]-origin[0])) / max(distance, 1e-6)
    return (3 <= forward <= distance+5 and cross_track <= 8
            and dist(radar.selected, target) <= 14)


@dataclass
class PendingPlay:
    play: Play
    origin: tuple[float, float]
    sent: float
    reception: Reception | None = None
    flight: bool = False


@dataclass
class MatchStats:
    passes: int = 0
    through_balls: int = 0
    regains: int = 0
    shots: int = 0
    restarts: int = 0
    goal_checks: int = 0

    def summary(self):
        return (f'{self.regains} regains · {self.passes} passes · {self.through_balls} through balls · '
                f'{self.shots} shots · {self.restarts} restarts')


class Drill:
    def __init__(self, phone, attack_right, log, stop, update, allow_feint=True, on_side=None, solo=False, on_interval=None,
                 orientation_gallery=None, on_trace=None):
        self.phone = phone
        self.attack_right = attack_right
        self.log = log
        self.stop = stop
        self.update = update
        self.stats = MatchStats()
        self.allow_feint = allow_feint
        self.on_side = on_side
        self.on_interval = on_interval
        self.on_trace = on_trace
        self.solo = solo
        gallery_path = os.environ.get('EFOOTBALL_ORIENTATION_GALLERY')
        self.orientation_gallery = (orientation_gallery if orientation_gallery is not None else
                                    AppearanceGallery.load(gallery_path) if gallery_path and not solo else None)

    def run(self):
        with ThreadPoolExecutor(max_workers=1) as touches:
            return self._run(touches)

    def _run(self, touches):
        self.phone.start_touch()
        gesture_future = None
        rate_start = last_decision = 0
        decisions = 0
        previous_stamp = 0
        recent = deque(maxlen=3)
        failed = deque(maxlen=6)
        pending = None
        previous_position = previous_phase = None
        stable = 0
        last_team = None
        defense = ('press', 'cover', 'recover', 'switch', 'intercept', 'match-up')
        history = deque(maxlen=36)
        last_feint = last_carry_fail = last_switch = last_loss = 0
        last_view = time.monotonic()
        waiting = False
        piece_frames = 0
        restart_attempts = 0
        restart_time = 0
        normal_frames = 0
        last_danger = 0
        last_kickoff = 0
        next_input = 0
        last_throw = 0
        last_run = 0
        last_heading = None
        orientation_track = OrientationTrack()
        visual_after = 0
        last_attack_turn = -10
        possession_since = None
        stalled_route = None
        kickoff_attempt_time = 0
        last_solo_feint = -10
        side_candidate = None
        side_frames = 0
        interval_candidate = None
        interval_frames = 0
        halftime_advanced = False
        interval_attempts = 0
        interval_stage = None
        retry_interval_at = 0
        replay_frames = 0
        replay_skip_at = 0
        sign = 1 if self.attack_right else -1
        own_goal = 0 if self.attack_right else PITCH_W

        while not self.stop.wait(.004):
            now = time.monotonic()
            if self.phone.error:
                raise RuntimeError(self.phone.error)
            snapshot = self.phone.latest
            if snapshot is None or snapshot[0] <= previous_stamp:
                continue
            previous_stamp, frame = snapshot
            if now-previous_stamp > .65:
                continue
            if gesture_future is not None and gesture_future.done():
                try:
                    gesture_future.result()
                except (RuntimeError, subprocess.TimeoutExpired) as failure:
                    self.log(f'Touch interrupted. Rechecking the live position ({failure}).')
                    self.phone.recover_touch()
                    pending = None
                    next_input = time.monotonic()+.45
                    gesture_future = None
                    continue
                gesture_future = None
                if pending and pending.play.kind == 'turn' and self.orientation_gallery is not None:
                    orientation_track.reset()
                    # Reject buffered frames captured before the gesture finished.
                    visual_after = time.monotonic()
            radar = read_radar(frame)
            if self.on_trace is not None:
                self.on_trace('state', previous_stamp, radar, pending.play if pending else None)
            interval = match_interval(frame) if not radar.controls_visible else None
            visual = None
            if self.orientation_gallery is not None:
                if (radar.controls_visible and radar.phase == 'own' and radar.selected and radar.carrier
                        and dist(radar.selected, radar.carrier) <= 4 and previous_stamp > visual_after
                        and not (pending and pending.play.kind == 'turn' and gesture_future is not None)):
                    visual = orientation_track.update(
                        observe(frame, selection_cursors(frame), classifier=self.orientation_gallery,
                                timestamp=previous_stamp), radar.selected)
                else:
                    orientation_track.reset()
            interval_frames = interval_frames+1 if interval and interval == interval_candidate else 1
            interval_candidate = interval
            if interval and interval_frames >= 3:
                if interval != interval_stage:
                    interval_stage = interval
                    interval_attempts = 0
                    retry_interval_at = 0
                if self.on_interval and (interval == 'fulltime' or not halftime_advanced):
                    try:
                        self.on_interval('halftime' if interval == 'halftime-menu' else interval, frame)
                    except OSError as exc:
                        self.log(f'Could not save match screen ({exc}).')
                if interval == 'fulltime':
                    return f'Full time. {self.stats.summary()}.'
                if not halftime_advanced and not self.stop.is_set():
                    halftime_advanced = True
                    self.attack_right = not self.attack_right
                    sign = -sign
                    own_goal = PITCH_W-own_goal
                    pending = previous_phase = previous_position = last_heading = None
                    possession_since = None
                    stable = 0
                    recent.clear()
                    failed.clear()
                    history.clear()
                    orientation_track.reset()
                    direction = 'Right goal' if self.attack_right else 'Left goal'
                    self.log(f'Half time. Switching ends and resuming toward the {direction.lower()}.')
                    if self.on_side is not None:
                        self.on_side(direction)
                if not self.stop.is_set() and interval_attempts < 3 and now >= retry_interval_at:
                    self.phone.command('shell', 'input', 'swipe', '2020', '985', '2020', '985', '115')
                    interval_attempts += 1
                    retry_interval_at = time.monotonic()+3
                continue
            inferred = match_hud_direction(frame)
            if inferred is None and match_scoreboard_visible(frame):
                inferred = infer_kickoff_direction(radar)
            side_frames = side_frames+1 if inferred is not None and inferred == side_candidate else 1
            side_candidate = inferred
            if inferred is not None and inferred != self.attack_right:
                if side_frames < 2:
                    continue
                self.attack_right = inferred
                sign = 1 if inferred else -1
                own_goal = 0 if inferred else PITCH_W
                pending = previous_phase = previous_position = last_heading = None
                stable = 0
                recent.clear()
                failed.clear()
                history.clear()
                orientation_track.reset()
                visual = None
                direction = 'Right goal' if inferred else 'Left goal'
                self.log(f'Match HUD confirmed the change of ends. {direction}.')
                if self.on_side is not None:
                    self.on_side(direction)
            on_replay = not radar.controls_visible and not interval and replay_banner(frame)
            replay_frames = replay_frames+1 if on_replay else 0
            if on_replay:
                if (replay_frames >= 3 and gesture_future is None and now >= replay_skip_at
                        and now-previous_stamp <= .15 and not self.stop.is_set()):
                    replay_skip_at = now+3
                    # Non-control area beside the replay title, so an already-
                    # ending replay cannot be turned into a gameplay input.
                    self.phone.command('shell', 'input', 'tap', '470', '86')
                    self.log('Skipping confirmed replay.')
                continue
            previous = next(((stamp, state) for stamp, state in reversed(history)
                             if previous_stamp-stamp >= .23), None)
            earlier_stamp, earlier_radar = previous if previous else (previous_stamp, None)
            sample_seconds = previous_stamp-earlier_stamp
            if earlier_radar and radar.phase == earlier_radar.phase:
                before = earlier_radar.carrier if radar.carrier else earlier_radar.selected
                active = radar.carrier or radar.selected
                heading = estimate_heading(active, before, sample_seconds)
                if heading:
                    last_heading = (now, active, radar.phase, heading)
                elif active and last_heading and now-last_heading[0] < .70 and radar.phase == last_heading[2]:
                    if dist(active, last_heading[1]) < 8:
                        heading = last_heading[3]
                radar = replace(radar, heading=heading)
            history.append((previous_stamp, radar))
            carrier = radar.carrier
            phase = radar.phase
            self.update(radar, pending.play if pending else None)
            piece = read_set_piece(frame, self.attack_right)
            piece_frames = piece_frames+1 if piece else 0
            if piece and gesture_future is not None:
                continue
            if piece and piece_frames >= 2:
                normal_frames = 0
                if pending and pending.play.kind == 'shoot':
                    self.finish_shot(pending)
                pending = None
                if now-restart_time >= 3.5 and restart_attempts < 3 and not self.stop.is_set():
                    restart_attempts += 1
                    restart_time = now
                    self.log(f'Taking our {piece.kind}.')
                    try:
                        self.phone.restart(piece, restart_attempts)
                    except (RuntimeError, subprocess.TimeoutExpired) as failure:
                        self.log(f'Restart touch interrupted. Rechecking the view ({failure}).')
                        self.phone.recover_touch()
                elif restart_attempts == 3 and not waiting and now-restart_time >= 4.0:
                    waiting = True
                    self.log('Restart view still active. Waiting for the game to change state.')
                continue
            if (piece or phase == 'restart' or not radar.controls_visible
                    or defending_corner(frame, radar, self.attack_right)):
                normal_frames = 0
                possession_since = None
                orientation_track.reset()
                if now-last_view > 2 and not waiting:
                    waiting = True
                    self.log('Waiting through a set piece, replay, or unreadable camera view.')
                if pending and pending.play.kind == 'shoot' and now-pending.sent > 2.6:
                    self.finish_shot(pending)
                    pending = None
                continue
            last_view = now
            normal_frames += 1
            if waiting or restart_attempts:
                if normal_frames < 3 or now-restart_time < 1.4:
                    continue
                if restart_attempts:
                    self.stats.restarts += 1
                    self.log(f'Restart completed. {self.stats.summary()}.')
                    restart_attempts = 0
                elif waiting:
                    self.log('Open play resumed.')
                waiting = False
                pending = None
                recent.clear()

            if phase in ('opponent','loose') and radar.ball and abs(radar.ball[0]-own_goal) < 38:
                last_danger = now
            if now-last_kickoff > 14 and kickoff_shape(radar, self.attack_right):
                last_kickoff = now
                if last_danger and now-last_danger < 17 and phase == 'own':
                    self.stats.goal_checks += 1
                    self.log('Our kickoff after a defensive chance. Check the replay for a conceded goal.')

            position = carrier if phase == 'own' else radar.ball if phase in ('loose', 'opponent') else None
            if position and previous_position and phase == previous_phase and hypot(
                    position[0]-previous_position[0], position[1]-previous_position[1]) < 11:
                stable += 1
            else:
                stable = 1 if position else 0
            if phase != 'own':
                possession_since = None
            elif possession_since is None or (previous_position and dist(position, previous_position) >= 11):
                possession_since = previous_stamp
            previous_phase, previous_position = phase, position
            if stable >= 2 and phase in ('own', 'opponent') and last_team != phase:
                if phase == 'own':
                    if last_team == 'opponent':
                        self.stats.regains += 1
                        self.log('Possession recovered. Scan forward before the defense sets.')
                    else:
                        self.log('Our possession confirmed.')
                else:
                    self.log('Opponent possession confirmed. Switching to defense.')
                    if last_team == 'own':
                        last_loss = now
                    recent.clear()
                last_team = phase

            throw = throw_in(radar, earlier_radar, sample_seconds) if now-last_throw > 3.5 else None
            if throw:
                play, origin = throw, radar.ball
            elif phase == 'own' and self.solo:
                origin = carrier
                practice_kickoff = (not match_scoreboard_visible(frame) and len(radar.opponents) <= 1
                                    and dist(carrier, (PITCH_W/2, PITCH_H/2)) <= 3
                                    and len(radar.teammates) >= 5
                                    and all((x-PITCH_W/2)*sign <= 4 for x, _ in radar.teammates))
                if (kickoff_shape(radar, self.attack_right) or practice_kickoff) and (
                        stalled_route or now-kickoff_attempt_time < 3):
                    if now-kickoff_attempt_time < 2:
                        continue
                    outlet = kickoff_outlet(radar, self.attack_right,
                                            tuple(target for at, kind, target in failed if kind == 'kickoff' and now-at < 12))
                    play = Play('kickoff', outlet, 'Take the required center restart, then resume solo dribbling') if outlet else None
                else:
                    play = choose_solo_play(radar, self.attack_right, ball_at_feet=ball_visible_at_feet(frame),
                                            previous=earlier_radar, avoid=stalled_route,
                                            allow_feint=now-last_solo_feint >= 2.2,
                                            settled_possession=bool(earlier_radar and earlier_radar.carrier
                                                                    and dist(carrier, earlier_radar.carrier) <= 9))
            elif phase == 'own':
                origin = carrier
                if kickoff_shape(radar, self.attack_right):
                    if now-kickoff_attempt_time < 2:
                        continue
                    outlet = kickoff_outlet(radar, self.attack_right,
                                            tuple(target for at, kind, target in failed if kind == 'kickoff' and now-at < 12))
                    play = Play('kickoff', outlet, 'Restart through a protected backward outlet') if outlet else None
                else:
                    touch_ready = now >= self.phone.fallback_until
                    can_feint = (touch_ready and self.allow_feint and now-last_solo_feint > 2.2 and radar.heading
                                 and ball_visible_at_feet(frame))
                    play = choose_space_play(radar, self.attack_right, tuple(recent), previous=earlier_radar,
                                          sample_seconds=sample_seconds, allow_feint=bool(can_feint),
                                          allow_carry=now-last_carry_fail > .65,
                                          allow_run=touch_ready and now-last_run > 5,
                                          allow_through=(touch_ready and possession_since is not None
                                                         and previous_stamp-possession_since >= .85),
                                          require_visual=self.orientation_gallery is not None, visual=visual,
                                          allow_turn=now-last_attack_turn >= 1.4,
                                          allow_loft=(touch_ready and os.environ.get('EFOOTBALL_LOFTED_OUTLET') == '1'
                                                      and possession_since is not None and previous_stamp-possession_since >= .22),
                                          allow_sprint=(possession_since is not None
                                                        and previous_stamp-possession_since >= .35),
                                          failed=tuple((kind, target) for stamp, kind, target in failed if now-stamp < 7))
            else:
                play = choose_defense(radar, self.attack_right, can_switch=now-last_switch > .85,
                                      after_loss=now-last_loss < 3, previous=earlier_radar,
                                      sample_seconds=sample_seconds, hunt_ball=self.solo)
                origin = radar.selected
            # Recompute on every new live frame, even during a hold or pass flight.
            # Never enqueue a decision behind a gesture already in progress.
            candidate = play, origin
            tick = time.monotonic()
            if not last_decision or tick-last_decision > .5:
                rate_start, decisions = tick, 0
            last_decision = tick
            decisions += 1
            if tick-rate_start >= 3:
                self.log(f'Live planning: {(decisions-1)/(tick-rate_start):.1f} decisions/s')
                rate_start, decisions = tick, 1
            if gesture_future is not None:
                continue
            if pending and pending.play.kind in defense and phase == 'own':
                pending = None
            if pending:
                play, sent_at = pending.play, pending.sent
                since = previous_stamp-sent_at
                if play.kind == 'shoot':
                    if since >= .05 and radar.ball and not carrier and (radar.ball[0]-pending.origin[0])*sign > 10:
                        pending.flight = True
                    if since >= (1.25 if pending.flight else 2.4):
                        self.finish_shot(pending)
                        pending = None
                        recent.clear()
                    continue
                if play.kind == 'turn' and self.orientation_gallery is not None:
                    if phase != 'own' or not carrier or dist(carrier, pending.origin) > 13:
                        pending = None
                    elif visually_aligned(pending.origin, play.target, visual):
                        self.log('Body turn visually confirmed. Rechecking available passing lanes.')
                        pending = None
                    elif now-visual_after < .45:
                        continue
                    else:
                        self.log('Body turn unconfirmed. Replanning without assuming alignment.')
                        failed.append((now, play.kind, play.target))
                        pending = None
                        continue
                elif play.kind in defense or play.kind == 'clear':
                    if since < .1:
                        continue
                    if play.kind == 'switch':
                        changed = radar.selected and dist(radar.selected, pending.origin) > 10
                        if not changed and since < .42:
                            continue
                        if changed and dist(radar.selected, play.target) <= 17:
                            self.log('Selected defender confirmed. Rechecking the open lanes.')
                        elif changed:
                            self.log('Selection moved to a different defender. Rechecking the open lanes.')
                    if (play.kind == 'press' and radar.selected and radar.ball and
                            dist(radar.selected, radar.ball)+5 < dist(pending.origin, play.target)):
                        self.log('Pressure closed the gap to the ball.')
                    pending = None
                else:
                    if play.kind == 'through ball' and since >= .04 and radar.ball and phase == 'loose':
                        ahead_of_runner = (radar.ball[0]-pending.reception.target[0])*sign >= 5
                        pending.flight |= ahead_of_runner and dist(radar.ball, play.target) <= 24
                    result = pending.reception.observe(radar) if pending.reception and since >= .12 else None
                    attempt_failed = False
                    verify_after = .5 if play.kind == 'turn' else 1.85 if play.kind == 'kickoff' else 2.5
                    if (play.kind == 'kickoff' and pending.reception
                            and kickoff_in_flight(pending.origin, pending.reception.target, radar)):
                        # Real Touch & Flick passes can remain in transit after
                        # the short no-release timeout. Only extend on evidence.
                        verify_after = min(4.4, 1.0 + dist(pending.origin, play.target)/13)
                    if play.arrival_seconds is not None:
                        release = THROUGH_RELEASE if play.kind == 'through ball' else GROUND_RELEASE
                        verify_after = max(1.15, min(3.4, play.arrival_seconds-release+.65))
                    if stable >= 2 and phase == 'opponent' and since > .26:
                        self.log(f'{play.kind.title()} lost. Recover inside the ball.')
                        attempt_failed = True
                    elif play.kind.startswith('solo '):
                        short_touch = play.kind == 'solo carry' and dist(play.target, pending.origin) <= 11
                        movement = dist(carrier, pending.origin) if carrier else 0
                        directed = play.kind in ('solo carry', 'solo sprint')
                        progress = progress_toward(pending.origin, play.target, carrier)
                        if (progress if directed else movement) >= (1.7 if short_touch else 2.5) and since >= .07:
                            stalled_route = None
                            if play.kind in ('solo double touch', 'solo marseille turn'):
                                self.log('Possession retained after the feint input. Check the animation in the recording.')
                            else:
                                self.log(f'{play.kind.title()} retained possession.')
                        elif directed and since >= .09 and progress <= -3:
                            stalled_route = play.target
                            attempt_failed = True
                            self.log(f'{play.kind.title()} moved opposite the chosen lane. Replanning.')
                        elif carrier and candidate[0] and candidate[0].kind in ('shoot', 'through ball'):
                            # A finishing or passing window can open during the touch.
                            stalled_route = None
                        elif since < (.87 if play.kind == 'solo sprint' else .48 if short_touch else .62):
                            continue
                        else:
                            stalled_route = play.target
                            self.log('Carry unconfirmed. Rechecking the available space.')
                            attempt_failed = True
                            if not self.solo and play.kind in ('solo carry', 'solo sprint'):
                                # Penalize only the stalled direction while we still have the ball.
                                if not carrier:
                                    last_carry_fail = now
                                failed.append((now, play.kind, play.target))
                                pending = None
                                continue
                    elif (play.kind in ('carry', 'sprint', 'turn') and since > .09
                          and progress_toward(pending.origin, play.target, carrier) >= 4):
                        self.log(f'{play.kind.title()} moved toward the chosen lane.')
                    elif play.kind == 'feint' and carrier and since > .43:
                        self.log('Our team kept the ball after the skill input.')
                    elif result == 'target':
                        self.stats.passes += 1
                        if play.kind in ('throw-in', 'kickoff'):
                            self.stats.restarts += 1
                        recent.append(pending.origin)
                        if play.kind == 'through ball' and pending.flight:
                            self.stats.through_balls += 1
                            self.log(f'Through ball ran ahead of the intended receiver and reached them. {self.stats.summary()}.')
                        elif play.kind == 'through ball':
                            self.log(f'Intended receiver found. Through-ball flight unconfirmed. {self.stats.summary()}.')
                        else:
                            self.log(f'Intended receiver confirmed for {play.kind}. {self.stats.summary()}.')
                    elif result == 'other':
                        recent.append(play.receiver or play.target)
                        self.log(f'{play.kind.title()} reached a different teammate.')
                        if play.kind == 'kickoff':
                            self.stats.restarts += 1
                        else:
                            attempt_failed = True
                    elif since > verify_after:
                        if play.kind in ('carry', 'sprint'):
                            last_carry_fail = now
                        recent.append(play.receiver or play.target)
                        self.log(f'{play.kind.title()} unconfirmed. Reading the new position.')
                        attempt_failed = True
                    else:
                        continue
                    pending = None
                    if attempt_failed:
                        failed.append((now, play.kind, play.target))
                        # This frame's candidate was ranked before the failure.
                        # Plan again before issuing another attack command.
                        continue

            play, origin = candidate
            if stable < 2 or now < next_input or time.monotonic()-previous_stamp > .15:
                continue
            if play is None or not origin:
                continue
            if (phase == 'own' and play.kind not in ('kickoff', 'throw-in')
                    and abs(origin[0]-own_goal) <= 34
                    and (possession_since is None or previous_stamp-possession_since < .22)):
                # A defender's selection ring can overlap a rival's ball for
                # a few frames in the box; don't switch to attacking taps yet.
                continue
            if (self.orientation_gallery is not None and play.kind in PASS_KINDS
                    and not visually_aligned(origin, play.target, visual)):
                continue
            if self.stop.is_set():
                break
            self.log(f'{play.kind.title()} toward ({play.target[0]:.0f}, {play.target[1]:.0f}). {play.reason}.')
            gesture_future = touches.submit(self.phone.gesture, play, origin, hunt_ball=self.solo)
            sent = time.monotonic()
            if self.on_trace is not None:
                self.on_trace('dispatch', previous_stamp, radar, play,
                              sent_stamp=round(sent, 6), origin=origin,
                              target=play.target, receiver=play.receiver,
                              attack_right=self.attack_right)
            if play.kind == 'turn':
                last_attack_turn = sent
                if self.orientation_gallery is not None:
                    orientation_track.reset()
            if play.kind in ('solo double touch', 'solo marseille turn'):
                last_solo_feint = sent
            if play.kind == 'kickoff':
                kickoff_attempt_time = sent
                stalled_route = None
                next_input = sent+.5
            if play.kind == 'feint':
                last_feint = sent
            if play.kind == 'switch':
                last_switch = sent
                last_heading = None
            if play.kind == 'throw-in':
                last_throw = sent
            if play.kind == 'pass and go':
                last_run = sent
            if play.kind != 'kickoff':
                next_input = sent+.08
            lead = play.target if play.kind == 'through ball' else None
            pending = PendingPlay(play, origin, sent, Reception(origin, play.receiver or play.target, lead)
                                  if play.kind in PASS_KINDS or play.kind in ('throw-in', 'kickoff') else None)
        return f'Stopped. {self.stats.summary()}.'

    def finish_shot(self, pending):
        if pending.flight:
            self.stats.shots += 1
            self.log(f'Shot flight confirmed toward goal. {self.stats.summary()}.')
        else:
            self.log('Shot gesture sent. Ball flight unseen.')
