"""Single-move practice controls for the phone's Touch & Flick setting."""

from math import dist, hypot

from tactics import PITCH_H, PITCH_W, Play, lane_clearance, match_scoreboard_visible, read_radar


PASS = ('Ground pass', 'Through ball', 'Lofted pass', 'Lofted through ball', 'Pass and go',
        'Pass and crossover', 'Stunning ground pass', 'Stunning through ball', 'Ground cross',
        'Lofted cross', 'Stunning cross')
SHOTS = ('Normal shot', 'Controlled shot', 'Chip shot', 'Stunning shot', 'Shot feint')
MOVES = ('Dribble', 'Dash dribble', 'Finesse dribble', 'Sharp touch', 'Stop dribble', 'Shield',
         'Double Touch', 'Marseille turn', 'Draw and open', 'Draw and close', 'Flip flap',
         'Scissors', 'Body feint', 'Step-over', 'Chop turn', 'Rainbow flick')
DEFENSE = ('Pressure', 'Match-up', 'Switch player', 'Shoulder charge', 'Slide tackle', 'Team press', 'Clearance')
COMMANDS = MOVES + PASS + SHOTS + DEFENSE

DIRECTIONS = {
    'Right': (1, 0), 'Up-right': (1, -1), 'Up': (0, -1), 'Up-left': (-1, -1),
    'Left': (-1, 0), 'Down-left': (-1, 1), 'Down': (0, 1), 'Down-right': (1, 1),
}


def practice_play(frame, command, direction, attack_right):
    if match_scoreboard_visible(frame):
        raise ValueError('Open Attacking Practice or Free Training to try individual commands.')
    radar = read_radar(frame)
    defending = command in DEFENSE
    origin = radar.selected if defending else radar.carrier
    if not radar.controls_visible or origin is None:
        raise ValueError('Wait for open play and a readable selected player.')
    if defending and radar.phase == 'own':
        raise ValueError('The defensive command requires the ball to be out of your possession.')
    side = 1 if attack_right else -1
    if direction != 'Auto':
        dx, dy = DIRECTIONS[direction]
        target = (origin[0]+dx*36/hypot(dx,dy), origin[1]+dy*36/hypot(dx,dy))
    elif command in PASS and radar.teammates:
        def score(point):
            advance = (point[0]-origin[0])*side
            return .6*advance-.24*dist(origin,point)+.65*lane_clearance(origin, point, radar.opponents)

        options = [point for point in radar.teammates if 16 <= dist(origin,point) <= 104]
        target = max(options, key=score, default=(origin[0]+side*30, origin[1]))
        if 'through ball' in command.lower():
            target = (target[0]+side*13, target[1])
    elif command in SHOTS:
        target = (PITCH_W if attack_right else 0, PITCH_H/2)
    elif defending and radar.ball and dist(origin, radar.ball) > 1:
        target = radar.ball
    else:
        target = (origin[0]+side*28, origin[1])
    run_to = (origin[0]+side*30, origin[1]+(12 if target[1] <= origin[1] else -12))
    return radar, Play(command, target, 'Attacking Practice', run_to=run_to), origin
