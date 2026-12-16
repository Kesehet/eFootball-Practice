"""Estimate when the ball and players can reach points on the minimap."""

from dataclasses import dataclass
from math import hypot, sqrt


Point = tuple[float, float]
METERS_PER_X = 105 / 264
METERS_PER_Y = 68 / 155
MAX_SPEED = 8.4
ACCELERATION = 10.5
PLAYING_REACH = 0.75
GROUND_RELEASE = .18
THROUGH_RELEASE = .80


@dataclass(frozen=True, slots=True)
class Motion:
    """Position in minimap coordinates and velocity in minimap pixels per second."""

    point: Point
    velocity: Point = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class PassWindow:
    """Positive margins favor the passer. All values are in seconds."""

    lane_margin: float
    receiver_margin: float
    ball_time: float


def _meters(dx, dy):
    return dx * METERS_PER_X, dy * METERS_PER_Y


def estimate_motion(points, old_points, dt):
    """Match unambiguous nearby dots. Drop uncertain or stale velocities."""
    points, old_points = tuple(points), tuple(old_points)
    if not points or not old_points or not .09 <= dt <= .68:
        return tuple(Motion(point) for point in points)

    distances = [
        [hypot(*_meters(point[0] - old[0], point[1] - old[1])) for old in old_points]
        for point in points
    ]
    nearest_now = [min(range(len(points)), key=lambda i: distances[i][j]) for j in range(len(old_points))]
    motions = []
    for i, point in enumerate(points):
        row = distances[i]
        j = min(range(len(old_points)), key=row.__getitem__)
        distance = row[j]
        ambiguity = any(k != j and candidate < distance + .65 for k, candidate in enumerate(row))
        ambiguity |= any(k != i and other[j] < distance + .65 for k, other in enumerate(distances))
        if (nearest_now[j] != i or ambiguity or distance < .45 or distance > MAX_SPEED * dt + .8):
            motions.append(Motion(point))
            continue
        old = old_points[j]
        # Damp matching noise. Cap even legitimate estimates before using a short-time projection.
        scale = min(.84 / dt, MAX_SPEED / distance)
        motions.append(Motion(point, ((point[0] - old[0]) * scale, (point[1] - old[1]) * scale)))
    return tuple(motions)


def arrival(motion, point, *, reaction=.16):
    """Time to play a ground ball near a point, including reaction and acceleration."""
    dx, dy = _meters(point[0] - motion.point[0], point[1] - motion.point[1])
    if hypot(dx, dy) <= PLAYING_REACH:
        return 0.0
    vx, vy = _meters(*motion.velocity)
    speed = hypot(vx, vy)
    if speed > MAX_SPEED:
        vx, vy = vx * MAX_SPEED / speed, vy * MAX_SPEED / speed
    dx, dy = dx - vx * reaction, dy - vy * reaction
    distance = hypot(dx, dy)
    if distance <= PLAYING_REACH:
        return reaction

    along = min(MAX_SPEED, (dx * vx + dy * vy) / distance)
    travel = distance - PLAYING_REACH
    ramp = (MAX_SPEED - along) / ACCELERATION
    ramp_distance = (along + MAX_SPEED) * .5 * ramp
    if travel >= ramp_distance:
        return reaction + ramp + (travel - ramp_distance) / MAX_SPEED
    return reaction + (sqrt(along * along + 2 * ACCELERATION * travel) - along) / ACCELERATION


def pass_window(origin, target, receiver, defenders, *, lead=False):
    """Compare approximate ground-ball travel with interception and control times."""
    defenders = tuple(defenders)
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    length = hypot(*_meters(dx, dy))
    if length <= .1:
        return PassWindow(-1.0, -1.0, 0.0)

    release = THROUGH_RELEASE if lead else GROUND_RELEASE
    drag = 2.0
    base_speed = 13.8 if lead else 15.0
    initial_speed = max(min(24.0, base_speed + .14 * length), sqrt(2 * drag * length + 49))

    def ball_at(distance):
        terminal = sqrt(initial_speed * initial_speed - 2 * drag * distance)
        return release + 2 * distance / (initial_speed + terminal)

    ball_time = ball_at(length)
    receiver_time = arrival(receiver, target, reaction=.10) if receiver is not None else ball_time
    opponent_time = min((arrival(player, target, reaction=.10) for player in defenders), default=float('inf'))
    control_time = max(receiver_time, ball_time) + .12
    receiver_margin = min(opponent_time - control_time, ball_time - receiver_time + .15)

    # Sample the body of the lane independently of the duel at the receiving point.
    lane_margin = float('inf')
    steps = max(3, min(11, round(length / 3.4)))
    for index in range(steps):
        fraction = .10 + .78 * index / (steps - 1)
        point = (origin[0] + dx * fraction, origin[1] + dy * fraction)
        opponent_time = min((arrival(player, point, reaction=.10) for player in defenders), default=float('inf'))
        lane_margin = min(lane_margin, opponent_time - ball_at(length * fraction))
    return PassWindow(lane_margin, receiver_margin, ball_time)
