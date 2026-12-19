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


def build_up_lines(players, attack_right):
    """Infer formation lines from separated radar clusters, not player identities."""
    depth = lambda p: p[0] if attack_right else PITCH_W-p[0]
    ordered = sorted(set(players), key=depth)
    if len(ordered) < 8:
        return {}
    if depth(ordered[0]) < 30 and depth(ordered[1])-depth(ordered[0]) >= 10:
        ordered = ordered[1:]  # Likely keeper, not a first-line outfield outlet.
    n = len(ordered)
    x = [depth(p) for p in ordered]
    partitions = []
    for i in range(2, min(5, n-3)+1):
        for j in range(i+2, n):
            if n-j > 3 or x[i-1] > 143 or x[j] < 136:
                continue
            a,b=x[i]-x[i-1],x[j]-x[j-1]
            if min(a,b) >= 9:
                partitions.append((min(a,b)+.30*(a+b),i,j))
    if not partitions:
        return {}
    partitions.sort(reverse=True)
    if len(partitions)>1 and partitions[0][0]-partitions[1][0] < 2:
        return {}  # The shape has no unambiguous line breaks.
    _,i,j=partitions[0]
    return {point: ('defender' if k < i else 'midfielder' if k < j else 'forward')
            for k,point in enumerate(ordered)}


PASS_KINDS = frozenset(('pass', 'pass and go', 'through ball'))


def visually_aligned(origin, target, observation, tolerance=28):
    return (observation is not None and observation.visually_confirmed
            and signed_heading(origin, target, observation.vector) >= cos(radians(tolerance)))


def protected_touch(origin, opponents, intent, attack_right=True):
    """Choose a short first touch away from pressure without losing the next move."""
    if len(opponents) < 5 or not 10 <= nearest(origin, opponents) <= 25:
        return None
    side = 1 if attack_right else -1
    marker = min(opponents, key=lambda p: dist(origin, p))
    distance = dist(origin, marker)
    length = dist(origin, intent) if intent else 0
    desired = ((intent[0]-origin[0])/length, (intent[1]-origin[1])/length) if length >= 4 else (side, 0)
    candidates = []
    for degrees in range(-180, 180, 30):
        angle = radians(degrees)
        dx, dy = cos(angle), sin(angle)
        target = (origin[0]+6*dx, origin[1]+6*dy)
        gain = dist(target, marker)-distance
        if (gain < 2 or not in_play(target, 8) or nearest(target, opponents) < 13
                or lane_clearance(origin, target, opponents) < 10):
            continue
        alignment = dx*desired[0]+dy*desired[1]
        candidates.append((3.8*alignment + .7*gain + .07*nearest(target, opponents), target))
    return max(candidates)[1] if candidates else None


def in_return_corridor(lane, point, side):
    start, finish = lane
    dx, dy = finish[0]-start[0], finish[1]-start[1]
    length = dist(start, finish)
    if not length or (point[0]-start[0])*side < 8:
        return False
    px, py = point[0]-start[0], point[1]-start[1]
    along = (px*dx+py*dy)/length
    across = abs(px*dy-py*dx)/length
    return 7 <= along <= length+12 and across <= 11


def choose_space_play(radar, attack_right=True, recent=(), *, previous=None, sample_seconds=0,
                      allow_feint=False, allow_carry=True, allow_run=True,
                      allow_through=True, failed=(), require_visual=False,
                      visual: Orientation | None = None, allow_turn=True, allow_sprint=True,
                      possession_first=False, progressive_outlets=False, tiki_taka=False,
                      return_lane=None, allow_sharp=False, structured_build_up=False, carrier_role=None,
                      forecast_forward_only=False, prepared_outlet=None, protect_own_goal=False,
                      midfield_feints=False):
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
    lines = build_up_lines((*teammates, origin), attack_right) if structured_build_up else {}
    source_line = (carrier_role or lines.get(origin)) if lines else None
    our_goal = 0 if attack_right else PITCH_W

    def keeper_zone(point):
        return abs(point[0]-our_goal) <= 23 and abs(point[1]-CENTER) <= 23

    keeper_receiving = protect_own_goal and (carrier_role == 'keeper' or keeper_zone(origin))

    def keeper_has_exit(point, incoming_seconds):
        # A missing opponent dot is not safe space in front of our goal.
        if len(defenders) < 8:
            return False
        # Leave time for the incoming kick, one controlled touch, then immediate release.
        keeper_time = min(arrival(p, point) for p in defenders)
        if keeper_time < incoming_seconds+1.02:
            return False
        for p in runners:
            outlet = projected(p, min(.8, incoming_seconds))
            if not 12 <= (outlet[0]-point[0])*side <= 56 or nearest(outlet, closing) < 14:
                continue
            if lane_clearance(point, outlet, closing) < 11:
                continue
            exit_window = pass_window(point, outlet, p, defenders)
            if exit_window.lane_margin >= .20 and exit_window.receiver_margin >= .18:
                return True
        return False


    def build_up_step(receiver, *, progress, receiver_space, lane, margin):
        if progress < 9 or receiver_space < 12 or lane < .15 or margin < .15:
            return None, 0
        link = source_line, lines.get(receiver)
        if link[0] in ('keeper', 'defender') and link[1] == 'midfielder':
            return 'Build-up: back line to midfield', 21
        if link == ('midfielder', 'forward'):
            return 'Build-up: midfield to forward line', 27
        return None, 0

    def offer(play, safety, bonus=0, *, direct_outlet=False):
        target = play.target
        if forecast_forward_only and play.kind != 'pass':
            return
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
            if not aligned and not (direct_outlet and not require_visual and radar.heading is None):
                if allow_turn and allow_carry and pressure >= (15 if require_visual else 12):
                    length = dist(origin, target)
                    step = tuple(a + (b-a)*min(7, length)/length for a, b in zip(origin, target))
                    turn_safe = (in_play(step, 7 if require_visual else 3)
                                 and lane_clearance(origin, step, opponents) >= 8)
                    if require_visual:
                        # Do not turn into the pressing defender to force a pass behind us.
                        turn_safe = (turn_safe and nearest(step, closing) >= 14
                                     and lane_clearance(origin, step, closing) >= 10)
                    if turn_safe:
                        repeat = any(kind == 'turn' and dist(point, step) < 7 for kind, point in failed)
                        if not repeat:
                            # With known facing, turn toward a planned outlet instead of drifting first.
                            turn_cost = 3 if require_visual and visual and visual.visually_confirmed else 8
                            turns.append((utility-turn_cost, Play('turn', step, 'Face the intended passing lane before release')))
                return
        candidates.append((utility, play))

    # Look for a timed runner at ball release, allowing for the hold in the through-ball gesture.
    ground_line = offside_limit(defenders, x, side, GROUND_RELEASE)
    through_line = offside_limit(defenders, x, side, THROUGH_RELEASE)

    def forward_exit_bonus(midfield_point):
        # Prefer the midfielder who can connect to the front, not just the closest one.
        # This ranks today's available pass. The next frame still has to recheck both lanes.
        next_line = offside_limit(defenders, midfield_point[0], side, GROUND_RELEASE)
        if next_line is None:
            return 0
        best = 0
        for forward in runners:
            if lines.get(forward.point) != 'forward':
                continue
            aim = projected(forward, .32)
            progress = (aim[0]-midfield_point[0])*side
            if (not 12 <= progress <= 65 or dist(aim,midfield_point) > 75 or not in_play(aim,5)
                    or aim[0]*side > next_line-2 or nearest(aim,closing) < 11
                    or lane_clearance(midfield_point,aim,closing) < 10):
                continue
            window = pass_window(midfield_point, aim, forward, defenders)
            if window.lane_margin >= .14 and window.receiver_margin >= .12:
                best = max(best, 6 + .24*min(progress,42))
        return best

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
            if protect_own_goal and keeper_zone(runner.point) and (tx-x)*side < -5:
                if not keeper_has_exit(aim, timely.ball_time):
                    continue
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
            retainable = (possession_first and 10 <= length <= 43 and aim_space >= 13
                          and timely.lane_margin >= .12 and timely.receiver_margin >= .08
                          and blocked_aim == 0)
            if retainable:
                # Short, uncontested outlets are preferable to a forced turn or a long carry.
                bonus += 21 + (6 if crowded else 0)
                if (progressive_outlets and progress >= 12 and aim_space >= 16 and exit_space >= 15
                        and timely.lane_margin >= .20 and timely.receiver_margin >= .18
                        and lane_clearance(aim, forward_exit, closing) >= 12):
                    # Reward a safe second action, not just a bigger forward pass.
                    bonus += 9 + min(progress, 27) * .55
                if (return_lane and in_return_corridor(return_lane, aim, side) and progress >= -6
                        and timely.lane_margin >= .22 and timely.receiver_margin >= .15):
                    bonus += 33
                    reason = 'Use the open give-and-go return lane'
            step_reason, step_bonus = build_up_step(runner.point, progress=progress, receiver_space=aim_space,
                                                    lane=timely.lane_margin, margin=timely.receiver_margin)
            on_prepared_lane = (prepared_outlet is not None and progress >= 12
                                and dist(runner.point, prepared_outlet) <= 8)
            clear_exit = (progress >= 12 and aim_space >= 14 and not blocked_aim
                          and pressure >= 11 and timely.lane_margin >= .20 and timely.receiver_margin >= .17
                          and lane_clearance(origin, aim, closing) >= 10 and nearest(aim, closing) >= 13)
            if forecast_forward_only and not clear_exit:
                continue
            if on_prepared_lane and clear_exit:
                reason, bonus = 'Prepared forward outlet', bonus+25
            if step_reason and not blocked_aim and reason not in ('Use the open give-and-go return lane',
                                                                   'Prepared forward outlet'):
                reason, bonus = step_reason, bonus+step_bonus
                if step_reason == 'Build-up: back line to midfield':
                    bonus += forward_exit_bonus(aim)
            offer(Play('pass', aim, reason, runner.point, arrival_seconds=timely.ball_time),
                  safety, bonus, direct_outlet=retainable and length <= 31 and pressure >= 11)
            old_run = 56 < remaining < 136 and 5 <= progress <= 36 and length <= 47 and safety >= .76
            quick_wall = (tiki_taka and retainable and 42 <= own_depth and 42 < remaining
                          and -6 <= progress <= 36 and 14 <= length <= 38 and safety >= .77)
            if allow_run and (quick_wall if tiki_taka else old_run):
                run = (x+side*23, clip(y+(13 if ty < y else -13), 9, PITCH_H-9))
                near_exit = (x+side*8, y+(4 if ty < y else -4))
                if (in_play(run) and nearest(run, opponents) >= 17
                        and lane_clearance(origin, run, opponents) >= 10
                        and lane_clearance(aim, run, opponents) >= 8
                        and (not quick_wall or (lane_clearance(near_exit, run, closing) >= 12
                                                and lane_clearance(aim, run, closing) >= 11))):
                    offer(Play('pass and go', aim, 'Play a short pass and break into the open return lane',
                               runner.point, run_to=run, arrival_seconds=timely.ball_time),
                          safety-.025, bonus+(17 if quick_wall else 6),
                          direct_outlet=quick_wall and length <= 31 and pressure >= 13)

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
            if possession_first and (clearance < 10 or window.lane_margin < -.06
                                     or window.receiver_margin < .06):
                # Do not trade possession for a contested race on the strength of wing space alone.
                continue
            safety = clip(.73+.46*min(window.lane_margin, window.receiver_margin, .50), .58, .96)
            if open_wing:
                safety = max(safety, .79)
            reason = 'Lead the winger down the line' if wide else 'Lead an onside runner who can reach the space first'
            step_reason, step_bonus = build_up_step(runner.point, progress=(tx-x)*side,
                                                    receiver_space=nearest(lead, closing),
                                                    lane=window.lane_margin, margin=window.receiver_margin)
            if step_reason == 'Build-up: midfield to forward line':
                reason = step_reason
            else:
                step_bonus = 0
            offer(Play('through ball', lead, reason, runner.point, arrival_seconds=window.ball_time),
                  safety, (40 if wide else 26) + min(nearest(lead, opponents), 25)*.21 + step_bonus)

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

    if (allow_sharp and allow_carry and 109 <= own_depth <= 223 and 12 <= pressure <= 28
            and radar.heading and len(opponents) >= 5):
        front_marker = min(opponents, key=lambda p: dist(origin, p))
        if (front_marker[0]-x)*side >= 3:
            for degrees in (-47, -31, 31, 47):
                angle = radians(degrees)
                dx, dy = side*cos(angle), sin(angle)
                end = (x+25*dx, y+25*dy)
                step = (x+6*dx, y+6*dy)
                # Beat an approaching marker diagonally, only when the next touch is ours.
                if not in_play(end, 12) or signed_heading(origin, end, radar.heading) < .12:
                    continue
                if min(lane_clearance(origin, end, opponents), lane_clearance(step, end, closing)) < 10:
                    continue
                finish_gap = nearest(end, closing)
                if finish_gap < max(17, pressure+4):
                    continue
                opponent_eta = min(arrival(p, end) for p in defenders)
                if opponent_eta < .88:
                    continue
                score = clip(.77+.009*(finish_gap-15), .77, .94)
                offer(Play('solo sharp touch', end, 'Accelerate diagonally through the free lane'), score, 24)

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
            if possession_first and (mid_clear < (9 if crowded else 11)
                                     or crowded and nearest(target, closing) < max(11, pressure+2)):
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
            if allow_feint and own_depth > (92 if midfield_feints else 150) and radar.heading and 8 <= pressure <= 18:
                feint = choose_feint(origin, radar.heading, target, opponents, side)
                if feint and nearest(feint.target, closing) >= 12 and in_play(feint.target, 9):
                    if midfield_feints:
                        # In midfield, beat one marker into open space, not another opponent.
                        if (len(opponents) < 5 or nearest(feint.target, closing) < max(16, pressure+5)
                                or min(lane_clearance(origin, feint.target, opponents),
                                       lane_clearance(origin, feint.target, closing)) < 8
                                or min(arrival(p, feint.target) for p in defenders) < .58):
                            continue
                    offer(feint, min(safety, .86), bonus+(19 if midfield_feints else 8))

    uncertain_box = own_depth <= 38 and abs(y-CENTER) <= 28 and len(defenders) < 8
    if protect_own_goal and (keeper_receiving or uncertain_box or own_depth <= 58 and pressure <= 18):
        # A keeper or a pressed defender cannot spend the next input turning or dribbling.
        outlets = [(value, play) for value,play in candidates if play.kind == 'pass'
                   and (play.target[0]-x)*side >= (11 if keeper_receiving else -3)
                   and not keeper_zone(play.target)
                   and nearest(play.target, closing) >= 14
                   and lane_clearance(origin, play.target, closing) >= 10
                   and (not keeper_receiving or pressure >= 13)
                   and (not uncertain_box or (play.target[0]-x)*side >= 15)]
        if outlets:
            return max(outlets, key=lambda option: option[0])[1]
        target = (x+side*62, 12 if y < CENTER else PITCH_H-12)
        return Play('clear', target, 'Emergency clearance: no quick safe outlet')
    if not candidates or (max(value for value, _ in candidates) < 0 and own_depth < 52 and pressure <= 14):
        if own_depth <= 55 and pressure <= 16:
            target = (x+side*55, 13 if y < CENTER else PITCH_H-13)
            return Play('clear', target, 'Clear away from the center under pressure')
    candidates.extend(turns)
    return max(candidates, key=lambda candidate: candidate[0])[1] if candidates else None
