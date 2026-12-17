"""Rank attacking actions by usable space and the risk of losing the ball."""

from math import cos, dist, radians, sin

from orientation import Orientation
from solo import choose_feint
from space_model import GROUND_RELEASE, THROUGH_RELEASE, arrival, estimate_motion, pass_window
from tactics import PITCH_H, PITCH_W, Play, lane_clearance, nearest


CENTER = PITCH_H / 2


def clip(value, lower, upper):
    return max(lower, min(value, upper))


def signed_heading(origin, target, heading):
    if not heading:
        return 0
    length = dist(origin, target)
    if length == 0:
        return 0
    return ((target[0]-origin[0])*heading[0]+(target[1]-origin[1])*heading[1])/length


def in_play(point, border=4):
    return border <= point[0] <= PITCH_W-border and border <= point[1] <= PITCH_H-border


def projected(player, seconds):
    x, y = player.point
    vx, vy = player.velocity
    return (clip(x+vx*seconds, 0, PITCH_W), clip(y+vy*seconds, 0, PITCH_H))


def offside_limit(defenders, ball_x, side, release):
    if len(defenders) < 2:
        return None
    line = sorted((projected(p, release)[0]*side for p in defenders), reverse=True)[1]
    return max(ball_x*side, line, PITCH_W/2*side)


def positional_value(point, goal):
    depth = 1-abs(point[0]-goal[0])/PITCH_W
    angle = 1-abs(point[1]-CENTER)/CENTER
    return 22*depth + 46*depth**3*(.25+.75*angle)


def alternate_receiver(origin, target, receiver, teammates):
    """The mobile pass gesture supplies a direction. Nearby players can take its aim."""
    tx, ty = target[0]-origin[0], target[1]-origin[1]
    length = dist(origin, target)
    for teammate in teammates:
        if teammate == receiver:
            continue
        dx, dy = teammate[0]-origin[0], teammate[1]-origin[1]
        along = (tx*dx+ty*dy)/length
        across = abs(tx*dy-ty*dx)/length
        if 10 < along < length-5 and across < 2.3+.09*along:
            return True
    return False


PASS_KINDS = frozenset(('pass', 'pass and go', 'through ball', 'lofted pass'))


def visually_aligned(origin, target, observation, tolerance=28):
    return (observation is not None and observation.visually_confirmed
            and signed_heading(origin, target, observation.vector) >= cos(radians(tolerance)))


def choose_space_play(radar, attack_right=True, recent=(), *, previous=None, sample_seconds=0,
                      allow_feint=False, allow_carry=True, allow_run=True,
                      allow_through=True, failed=(), require_visual=False,
                      visual: Orientation | None = None, allow_turn=True, allow_sprint=True, allow_loft=False):
    origin = radar.carrier
    if origin is None or not radar.controls_visible:
        return None

    x, y = origin
    side = 1 if attack_right else -1
    goal = (PITCH_W if attack_right else 0, CENTER)
    remaining = abs(goal[0]-x)
    own_depth = PITCH_W-remaining
    teammates = tuple(point for point in radar.teammates if dist(point, origin) >= 7)
    opponents = radar.opponents
    runners = estimate_motion(teammates, previous.teammates if previous else (), sample_seconds)
    defenders = estimate_motion(opponents, previous.opponents if previous else (), sample_seconds)
    closing = tuple(projected(player, .42) for player in defenders)
    pressure = min(nearest(origin, opponents), nearest(origin, closing))
    crowded = pressure < 19 or min(y, PITCH_H-y) < 13
    own_danger = 15 + 22*(1-min(own_depth, 115)/115)**2 * (1-.55*abs(y-CENTER)/CENTER)
    current_value = positional_value(origin, goal)
    candidates = []
    turns = []

    def offer(play, safety, bonus=0):
        target = play.target
        variation = 0 if play.kind in ('shoot', 'clear') else sum(dist(p,target) < 15 for p in recent)*7
        if play.kind != 'clear' and any(play.kind == kind and dist(point, target) < 15 for kind, point in failed):
            variation += 24
        # Score retained territory, resulting threat and the location of a possible turnover.
        value = positional_value(target, goal)-current_value
        utility = safety*(10+value+bonus) - (1-safety)*own_danger - variation
        if play.kind in PASS_KINDS:
            # Legacy mode preserves motion-based play. Strict mode never uses it as visual evidence.
            aligned = (visually_aligned(origin, target, visual) if require_visual else
                       signed_heading(origin, target, radar.heading) >= .70710678)
            if not aligned:
                if allow_turn and allow_carry and pressure >= 12:
                    length = dist(origin, target)
                    step = tuple(a + (b-a)*min(7, length)/length for a, b in zip(origin, target))
                    if in_play(step, 3) and lane_clearance(origin, step, opponents) >= 8:
                        repeat = any(kind == 'turn' and dist(point, step) < 7 for kind, point in failed)
                        if not repeat:
                            turns.append((utility-8, Play('turn', step, 'Face the intended passing lane before release')))
                return
        candidates.append((utility, play))

    # Look for a timed runner at ball release, allowing for the hold in the through-ball gesture.
    ground_line = offside_limit(defenders, x, side, GROUND_RELEASE)
    through_line = offside_limit(defenders, x, side, THROUGH_RELEASE)

    for runner in runners:
        tx, ty = runner.point
        aim = projected(runner, .34)
        length = dist(origin, aim)
        if not 10 <= length <= 112 or not in_play(aim, 2):
            continue
        aim_space = nearest(aim, opponents)
        progress = (aim[0]-x)*side
        blocked_aim = alternate_receiver(origin, aim, runner.point, teammates)
        timely = pass_window(origin, aim, runner, defenders)
        release_x = projected(runner, GROUND_RELEASE)[0]*side
        safe_line = max(x*side, PITCH_W/2*side)
        onside = (release_x <= safe_line or (ground_line is not None and release_x <= ground_line-2)
                  or not opponents and len(teammates) < 5)
        if onside and timely.lane_margin >= -.16 and timely.receiver_margin >= -.14 and aim_space >= 5:
            safety = clip(.70+.38*min(timely.lane_margin, timely.receiver_margin, .63)
                          -.23*blocked_aim-.0012*max(0, length-54), .28, .98)
            facing = signed_heading(origin, aim, radar.heading)
            if facing < -.5:
                safety -= .10
            forward_exit = (clip(aim[0]+side*15, 4, PITCH_W-4), aim[1])
            exit_space = nearest(forward_exit, opponents)
            width_gain = abs(aim[1]-y)
            switch = width_gain >= 53 and aim_space >= 23 and progress >= -18
            reason = ('Switch toward the free side' if switch else 'Find a teammate with a forward exit'
                      if progress >= 9 else 'Recycle through an available outlet')
            bonus = min(exit_space, 28)*.33 + (6 if switch else 0)
            if remaining <= 72 and abs(aim[0]-goal[0]) <= 32 and abs(aim[1]-CENTER) <= 18:
                bonus += 18
            if crowded and length <= 47 and safety >= .72 and progress >= -12:
                bonus += 10 if own_depth < 150 else 5
            if progress < -15 and own_depth < 155:
                bonus -= min(22, (-progress-15)*.55)
            offer(Play('pass', aim, reason, runner.point, arrival_seconds=timely.ball_time), safety, bonus)
            if allow_run and 56 < remaining < 136 and 5 <= progress <= 36 and length <= 47 and safety >= .76:
                run = (x+side*23, clip(y+(13 if ty < y else -13), 9, PITCH_H-9))
                if (in_play(run) and nearest(run, opponents) >= 17
                        and lane_clearance(origin, run, opponents) >= 10
                        and lane_clearance(aim, run, opponents) >= 8):
                    offer(Play('pass and go', aim, 'Pass and run into a free return lane', runner.point,
                               run_to=run, arrival_seconds=timely.ball_time), safety-.04, bonus+6)

        if (allow_loft and onside and own_depth < 130 and len(defenders) >= 2
                and 43 <= length <= 91 and progress >= 29 and pressure >= 12
                and not blocked_aim and timely.lane_margin < -.12):
            flight = .44 + .012*length
            landing = projected(runner, min(flight*.63, .84))
            arrival_gap = min(arrival(d, landing) for d in defenders)-arrival(runner, landing)
            if (in_play(landing, 6) and nearest(landing, closing) >= 17
                    and arrival_gap >= max(.6, flight-.38)):
                safety = clip(.65+.09*arrival_gap-.0015*max(0, length-60), .60, .83)
                offer(Play('lofted pass', landing, 'Lift over the press to an open outlet',
                           runner.point, arrival_seconds=flight), safety, 14)

        vx, _ = runner.velocity
        at_release = projected(runner, THROUGH_RELEASE)
        wide = min(ty, PITCH_H-ty) <= 36
        # A winger can accelerate from just behind a central carrier.
        minimum = -6 if wide else 5
        if (not allow_through or through_line is None or pressure < (10 if wide else 12)
                or own_depth < (44 if wide else 68) or vx*side < (3 if wide else 4)
                or not minimum <= (tx-x)*side <= 83 or at_release[0]*side > through_line-2):
            continue
        # Lead a runner into the path of the pass and away from a defender's reach.
        for lead_time in (1.12, 1.52, 1.85):
            lead = projected(runner, lead_time)
            # Give a slower diagonal run enough forward lead to separate it from a pass to feet.
            lead = (tx + side*max(9, (lead[0]-tx)*side), lead[1])
            if wide:
                lead = (tx + side*clip((lead[0]-tx)*side + 4, 13, 28),
                        clip(lead[1], max(8, ty-6), min(PITCH_H-8, ty+6)))
            lead_distance = dist(lead, runner.point)
            if not in_play(lead, 6) or not 8 <= lead_distance <= 35 or dist(origin, lead) > 115:
                continue
            if alternate_receiver(origin, lead, runner.point, teammates) or nearest(lead, opponents) < 10:
                continue
            window = pass_window(origin, lead, runner, defenders, lead=True)
            # The receiver can challenge for a rolling pass in the final steps.
            # Reject blocked lanes and races that clearly favor a defender.
            clearance = lane_clearance(origin, lead, opponents)
            # A wide runner can meet a rolling ball before its nominal endpoint.
            # Check who reaches the channel first as well as the endpoint model.
            open_wing = (wide and clearance >= 10 and nearest(lead, opponents) >= 16
                         and arrival(runner, lead) + .18 < min(arrival(d, lead) for d in defenders)
                         and window.lane_margin >= -.65)
            if clearance < 7 or (not open_wing and (window.lane_margin < -.30 or window.receiver_margin < -.12)):
                continue
            safety = clip(.73+.46*min(window.lane_margin, window.receiver_margin, .50), .58, .96)
            if open_wing:
                safety = max(safety, .79)
            reason = 'Lead the winger down the line' if wide else 'Lead an onside runner who can reach the space first'
            offer(Play('through ball', lead, reason, runner.point,
                       arrival_seconds=window.ball_time),
                  safety, (40 if wide else 26) + min(nearest(lead, opponents), 25)*.21)

    keeper = min((p for p in defenders if abs(p.point[0]-goal[0]) < 22 and abs(p.point[1]-CENTER) < 18),
                 key=lambda p: abs(p.point[0]-goal[0]), default=None)
    blockers = tuple(p.point for p in defenders if p != keeper)
    # 32 radar units are about 12.7 m, well inside the 16.5 m penalty area.
    # Stay central and recycle possession if no direct lane is available.
    if 3 <= remaining <= 32 and abs(y-CENTER) <= min(18, remaining*.65+4):
        for target in (goal, (goal[0], CENTER-6), (goal[0], CENTER+6)):
            gap = lane_clearance(origin, target, blockers)
            if gap < 7:
                continue
            keeper_gap = abs(keeper.point[1]-target[1]) if keeper else 10
            quality = clip(.50 + .012*min(gap, 21) + .012*keeper_gap
                           -.0038*remaining-.0034*abs(y-CENTER), .27, .94)
            offer(Play('shoot', target, 'Finish from a clear central position inside the box'), quality, 56)

    if allow_carry:
        for degrees in (0, -25, 25, -48, 48, -74, 74, -105, 105, 155):
            angle = radians(degrees)
            dx, dy = side*cos(angle), sin(angle)
            length = 10 if crowded else 20
            target = (x+dx*length, y+dy*length)
            if not in_play(target, 5):
                continue
            heading = signed_heading(origin, target, radar.heading)
            step = (x+dx*min(7, length/2), y+dy*min(7, length/2))
            mid_clear = min(nearest(step, opponents), lane_clearance(step, target, opponents))
            mid_clear = min(mid_clear, nearest(target, closing), lane_clearance(step, target, closing))
            if crowded and min(target[1], PITCH_H-target[1]) < 9 and abs(target[1]-CENTER) >= abs(y-CENTER):
                continue
            if mid_clear < 7:
                continue
            dash = (allow_sprint and not crowded and pressure >= 23 and len(opponents) >= 2 and mid_clear >= 17 and nearest(target, opponents) >= 19 and dx*side > .5
                    and radar.heading is not None and heading >= .40)
            reach = min((arrival(p,target) for p in defenders), default=2.5)
            safety = clip(.55 + .018*min(mid_clear, 20)+.13*min(reach-.55, .55), .36, .98)
            safety -= max(0, .25-heading)*(.12 if pressure < 22 else .05)
            inward = abs(y-CENTER)-abs(target[1]-CENTER)
            bonus = .38*max(0, (target[0]-x)*side) + (max(0, inward)*.52 if remaining < 95 else 0)
            if crowded:
                bonus += .7*min(10, nearest(target, closing)-pressure) + .45*inward
                if own_depth < 150:
                    bonus -= 6
            if radar.heading and heading < -.15 and pressure < 22:
                bonus -= 8
            if remaining <= 60:
                dash = False
                if abs(target[0]-goal[0]) <= 32 and abs(target[1]-CENTER) <= 18:
                    bonus += 14
            kind = 'solo sprint' if dash else 'solo carry'
            offer(Play(kind, target, 'Accelerate through a clear lane' if dash else 'Carry into the open lane'), safety, bonus)
            if allow_feint and own_depth > 150 and radar.heading and 8 <= pressure <= 18:
                feint = choose_feint(origin, radar.heading, target, opponents, side)
                if feint and nearest(feint.target, closing) >= 12 and in_play(feint.target, 9):
                    offer(feint, min(safety, .86), bonus+8)

    if not candidates or (max(value for value, _ in candidates) < 0 and own_depth < 52 and pressure <= 14):
        if own_depth <= 55 and pressure <= 16:
            target = (x+side*55, 13 if y < CENTER else PITCH_H-13)
            return Play('clear', target, 'Clear away from the center under pressure')
    candidates.extend(turns)
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None
