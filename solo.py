"""Select short dribbling routes for the current ball carrier."""

from math import cos, dist, radians, sin

from tactics import PITCH_H, PITCH_W, Play, lane_clearance, nearest


def choose_solo_play(radar, attack_right, *, ball_at_feet, previous=None, avoid=None, allow_feint=True,
                     settled_possession=False):
    origin = radar.carrier
    if not radar.controls_visible or origin is None:
        return None

    x, y = origin
    side = 1 if attack_right else -1
    goal = (PITCH_W if attack_right else 0, PITCH_H / 2)
    remaining = abs(goal[0] - x)
    keeper = min((point for point in radar.opponents
                  if abs(point[0]-goal[0]) < 17 and abs(point[1]-goal[1]) < 16),
                 key=lambda point: abs(point[0]-goal[0]), default=None)
    defenders = tuple(point for point in radar.opponents if point != keeper)
    if (ball_at_feet or settled_possession) and 6 <= remaining <= 54 and abs(y-goal[1]) <= 34:
        targets = (goal, (goal[0], goal[1]-6), (goal[0], goal[1]+6))
        target = max(targets, key=lambda point: lane_clearance(origin, point, defenders)
                     + (.4*abs(keeper[1]-point[1]) if keeper else 0))
        if lane_clearance(origin, target, defenders) >= 7:
            return Play('shoot', target, 'Shoot after the solo carry')

    # The next touch has to clear immediate pressure and leave a second exit open.
    obstacles = radar.opponents
    if previous is not None:
        obstacles = tuple(anticipate(point, previous.opponents) for point in obstacles)
    pressure = nearest(origin, obstacles)
    routes = []
    for degrees in (0, 24, -24, 47, -47, 72, -72, 97, -97, 128, -128, 165, -165):
        angle = radians(degrees)
        hx, hy = side * cos(angle), sin(angle)
        length = 19 if pressure < 16 else 29
        target = (x + hx * length, y + hy * length)
        if not (4 <= target[0] <= PITCH_W - 4 and 6 <= target[1] <= PITCH_H - 6):
            continue
        first = (x + hx * 8, y + hy * 8)
        clearance = min(nearest(first, obstacles), lane_clearance(first, target, obstacles))
        room = nearest(target, obstacles)
        next_x = min(PITCH_W-4, max(4, target[0] + side*13))
        follow = (next_x, target[1] + max(-8, min(8, (goal[1] - target[1]) * .24)))
        continuation = min(nearest(follow, obstacles), lane_clearance(target, follow, obstacles))
        progress = hx*length*side
        central_gain = abs(y-goal[1])-abs(target[1]-goal[1])
        toward_box = remaining < 98 and abs(y-goal[1]) > 24
        score = (2.4*min(clearance, 14) + .90*min(room, 19) + .72*min(continuation, 18)
                 + (0.72 if toward_box else 1.12)*progress + (1.58 if toward_box else .22)*central_gain)
        if clearance < 9:
            score -= 5*(9-clearance)
        if radar.heading:
            score += 3 * (hx*radar.heading[0] + hy*radar.heading[1])
        if avoid and dist(avoid, target) < 14:
            score -= 22
        routes.append((score, clearance, room, target))
    if not routes:
        return None

    _, clearance, room, target = max(routes)
    if allow_feint and ball_at_feet and radar.heading:
        feint = choose_feint(origin, radar.heading, target, obstacles, side)
        if feint:
            return feint
    open_lane = clearance >= 13 and room >= 17 and pressure >= 16
    if (ball_at_feet or radar.heading) and open_lane and (target[0]-x)*side >= 13:
        return Play('solo sprint', target, 'Accelerate through the open lane')
    if ball_at_feet and radar.heading and 12 <= pressure < 20 and clearance >= 11 and room >= 17:
        return Play('solo sharp touch', target, 'Push the ball into space as the defender steps in')
    if ball_at_feet and radar.heading and pressure < 16:
        return Play('solo finesse', target, 'Use a close touch to turn away from pressure')
    return Play('solo carry', target, 'Steer away from the defenders toward the next opening')


def choose_feint(origin, heading, route, opponents, side):
    x, y = origin
    hx, hy = heading
    if hx*side < -.25:
        return None
    defender = min(opponents, key=lambda point: dist(point, origin), default=None)
    if defender is None or not 7 <= dist(defender, origin) <= 20:
        return None
    dx, dy = defender[0]-x, defender[1]-y
    ahead = dx*hx+dy*hy
    across = dx*(-hy)+dy*hx
    if ahead < 2:
        return None
    if abs(across) >= 4 and ahead >= 4:
        forward = (x+18*hx, y+18*hy)
        if (6 <= forward[0] <= PITCH_W-6 and 8 <= forward[1] <= PITCH_H-8
                and lane_clearance(origin, forward, opponents) >= 7 and nearest(forward, opponents) >= 11):
            return Play('solo double touch', forward, 'Double Touch past a defender on the shoulder')

    route_x, route_y = route[0]-x, route[1]-y
    lateral = 1 if route_x*(-hy)+route_y*hx >= 0 else -1
    direction = (-hy*lateral, hx*lateral)
    exit_point = (x+17*direction[0], y+17*direction[1])
    if (abs(across) < 9 and direction[0]*side >= -.4
            and 7 <= exit_point[0] <= PITCH_W-7 and 9 <= exit_point[1] <= PITCH_H-9
            and lane_clearance(origin, exit_point, opponents) >= 8 and nearest(exit_point, opponents) >= 12):
        return Play('solo marseille turn', exit_point, 'Marseille Turn toward the open side')
    return None


def anticipate(point, previous):
    old = min(previous, key=lambda candidate: dist(point, candidate), default=point)
    travel = dist(point, old)
    if not 2 <= travel <= 10 or sum(dist(point, p) < travel+3 for p in previous) > 1:
        return point
    return tuple(current + (current-before)*.6 for current, before in zip(point, old))
