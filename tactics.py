import os
from dataclasses import dataclass
from math import atan2, cos, dist, hypot, pi

import cv2
import numpy as np


WIDTH, HEIGHT = 2340, 1080
RADAR_X, RADAR_Y = 1038, 867
PITCH_W, PITCH_H = 264, 155
Point = tuple[float, float]


@dataclass(frozen=True)
class Radar:
    teammates: tuple[Point, ...] = ()
    opponents: tuple[Point, ...] = ()
    carrier: Point | None = None
    controls_visible: bool = False
    ball: Point | None = None
    selected: Point | None = None
    phase: str = 'unknown'
    heading: Point | None = None


def components(mask):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return zip(stats[1:], centers[1:])


@dataclass(frozen=True)
class SetPiece:
    kind: str
    ball: Point


def read_set_piece(frame, attack_right=True):
    if frame.shape[:2] != (HEIGHT, WIDTH):
        return None
    # The kicker's view has a connected bright cyan aiming ribbon well into the pitch.
    sample = frame[230:805:4, 820:1490:4].astype(np.int16)
    r, g, b = sample.transpose(2, 0, 1)
    ribbon = (r < 105) & (g > 130) & (b > 125) & (g > r+62) & (b > r+60)
    if not any(h >= 35 and w >= 4 and area >= 150 for (_, _, w, h, area), _ in components(ribbon)):
        return None
    pad = 5
    r, g, b = frame[RADAR_Y-pad:RADAR_Y+PITCH_H+pad, RADAR_X-pad:RADAR_X+PITCH_W+pad].astype(np.int16).transpose(2,0,1)
    ball = find_ball((r > 180) & (g > 150) & (b < 90) & (r > g-10), pad)
    if ball is None:
        return None
    x, y = ball
    attacking_x = x if attack_right else PITCH_W-x
    if attacking_x < 22 and abs(y-PITCH_H/2) < 37:
        return SetPiece('goal kick', ball)
    if attacking_x > PITCH_W-14 and min(y, PITCH_H-y) < 14:
        return SetPiece('corner', ball)
    if attacking_x > PITCH_W-34 and abs(y-PITCH_H/2) < 11:
        return SetPiece('penalty or central free kick', ball)
    if 3 <= x <= PITCH_W-3 and 3 <= y <= PITCH_H-3:
        return SetPiece('free kick', ball)
    return None


def goal_kick_outlet(origin, radar, attack_right):
    if min(len(radar.teammates),len(radar.opponents)) < 5:
        return None
    side=1 if attack_right else -1
    options=[p for p in radar.teammates if 9 <= dist(origin,p) <= 58
             and (p[0]-origin[0])*side >= -1 and nearest(p,radar.opponents) >= 13
             and lane_clearance(origin,p,radar.opponents) >= 10]
    return max(options, key=lambda p:min(nearest(p,radar.opponents),35)-.28*dist(origin,p), default=None)


def read_goal_kick_wide(frame):
    return read_radar(frame,read_restart=True)


def kickoff_shape(radar, attack_right):
    if radar.ball is None or len(radar.opponents) < 8 or len(radar.teammates) < 8:
        return False
    if dist(radar.ball, (PITCH_W/2, PITCH_H/2)) > 5:
        return False
    side = 1 if attack_right else -1
    own = sum((x - PITCH_W/2)*side <= 4 for x, _ in radar.teammates)
    other = sum((x - PITCH_W/2)*side >= -4 for x, _ in radar.opponents)
    return own >= len(radar.teammates)-1 and other >= len(radar.opponents)-1


def kickoff_outlet(radar, attack_right, avoid=()):
    origin = radar.carrier
    if origin is None:
        return None
    side = 1 if attack_right else -1
    options = [p for p in radar.teammates if 8 <= dist(origin, p) <= 48 and (p[0]-origin[0])*side <= -3]
    if not options:
        options = [p for p in radar.teammates if 6 <= dist(origin, p) <= 50]
    alternatives = [p for p in options if all(dist(p, q) > 9 for q in avoid)]
    if alternatives:
        options = alternatives
    return max(options, key=lambda p: min(lane_clearance(origin, p, radar.opponents), 40)
               + .45*min(nearest(p, radar.opponents), 45)-.37*dist(origin, p), default=None)


def match_scoreboard_visible(frame):
    if frame.shape[:2] != (HEIGHT, WIDTH):
        return False
    # The centered HUD is normalized separately. A cutout can leave the left-aligned scoreboard farther right.
    for offset in (0, 41, -41):
        red, green, blue = frame[31, np.array([235, 333, 485])+offset].T
        if np.all((red > 180) & (green > 180) & (blue < 90)):
            return True
    return False


def defending_corner(frame, radar, attack_right=True):
    """Distinguish an opponent's corner setup from a loose ball in the corner."""
    if (radar.phase not in ('loose', 'opponent') or radar.ball is None
            or frame.shape[:2] != (HEIGHT, WIDTH)):
        return False
    x, y = radar.ball
    own_depth = x if attack_right else PITCH_W-x
    if not (-2 <= own_depth <= 8 and -2 <= min(y, PITCH_H-y) <= 7):
        return False
    if not match_scoreboard_visible(frame):
        return False
    # The compact white Set Piece Strategies card uses these upper/lower
    # strips; requiring both edges avoids treating a white kit as the card.
    white = np.all(frame[150:296:3, 1810:2230:5] > 232, axis=2)
    return (white[10:15, 7:75].mean() > .95 and white[34:39, 7:75].mean() > .95
            and white[:4].mean() < .20 and white[-4:].mean() < .20)


def match_hud_direction(frame):
    if not match_scoreboard_visible(frame):
        return None
    icon = frame[48:80,1945:1995]
    left, right = icon[:,:23], icon[:,27:]

    def color(tile):
        red, green, blue = tile.T
        cyan = np.count_nonzero((red < 75) & (green > 202) & (blue > 202))
        pink = np.count_nonzero((red > 225) & (green < 95) & (blue > 70) & (blue < 145))
        if cyan >= 95 and pink <= 12:
            return 'cyan'
        if pink >= 95 and cyan <= 12:
            return 'pink'
        return None

    colors = color(left), color(right)
    if colors == ('cyan', 'pink'):
        return True
    if colors == ('pink', 'cyan'):
        return False
    return None


def replay_banner(frame):
    if frame.shape[:2] != (HEIGHT, WIDTH) or match_scoreboard_visible(frame):
        return False
    # The yellow six-letter Replay label sits on a solid navy ribbon. Check
    # glyph geometry and the navy margins, not just the background colour.
    r, g, b = frame[58:108, 170:690].transpose(2, 0, 1)
    glyphs = sorted((x, y, w, h) for (x, y, w, h, area), _ in
                    components((r > 174) & (g > 170) & (b < 75))
                    if 4 <= w <= 24 and 12 <= h <= 28 and 50 <= area <= 275)
    blue = (r < 40) & (g < 40) & (b > 65) & (b < 145)
    for j in range(len(glyphs)-5):
        letters = glyphs[j:j+6]
        left, right = letters[0][0], letters[-1][0]+letters[-1][2]
        if (91 <= right-left <= 106 and max(y for _, y, _, _ in letters)-min(y for _, y, _, _ in letters) <= 10
                and 112 <= left and right+112 <= blue.shape[1]
                and blue[6:42,left-105:left-20].mean() >= .85
                and blue[6:42,right+20:right+105].mean() >= .85):
            return True
    return False


def is_halftime_menu(frame):
    # The 45:00 summary follows the yellow halftime banner. It has a different
    # button/card layout; the similar full-time menu lacks the four-digit clock.
    card_points = frame[[450, 480, 730, 800], [600, 1680, 750, 800]]
    if not np.all(card_points.min(axis=1) > 225):
        return False
    red, green, blue = frame[995, [1825, 1930, 2040]].T
    if not np.all((red < 90) & (green > 90) & (blue > 210)):
        return False
    r, g, b = frame[48:95, 1080:1320].transpose(2, 0, 1)
    parts = tuple(components((r > 175) & (g > 170) & (b < 85)))
    digits = sorted(x for (_, _, w, h, area), (x, _) in parts
                    if 9 <= w <= 22 and 21 <= h <= 35 and area >= 105)
    dots = sorted((x, y) for (_, _, w, h, area), (x, y) in parts
                  if 3 <= w <= 7 and 3 <= h <= 7 and area >= 8)
    return (len(digits) == 4 and len(dots) == 2 and abs(dots[1][0]-dots[0][0]) <= 2
            and 9 <= abs(dots[1][1]-dots[0][1]) <= 19
            and digits[1]+8 < dots[0][0] < digits[2]-8)


def match_interval(frame):
    if frame.shape[:2] != (HEIGHT, WIDTH):
        return None
    if is_halftime_menu(frame):
        return 'halftime-menu'
    r, g, b = frame[250, [960,1020,1280,1900,2150]].T
    if not np.all((r > 190) & (g > 190) & (b < 50)):
        return None
    r, g, b = frame[301, [960,1100,1220,1280]].T
    if not np.all((r < 35) & (g < 35) & (b > 70) & (b < 140)):
        return None
    r, g, b = frame[971, [1900,2150]].T
    if not np.all((r < 35) & (g > 110) & (b > 215)):
        return None
    label = frame[254:289,1060:1290]
    _, columns = np.nonzero((label[:,:,0] < 120) & (label[:,:,1] < 120))
    if not 1100 < len(columns) < 1850:
        return None
    width = columns.max()-columns.min()+1
    if 133 <= width <= 145:
        return 'halftime'
    if 121 <= width <= 130:
        return 'fulltime'
    return None


def infer_kickoff_direction(radar):
    for right in (True, False):
        if not kickoff_shape(radar, right):
            continue
        our_end = 0 if right else PITCH_W
        their_end = PITCH_W-our_end

        def keeper_at(points, end):
            return any(abs(x-end) < 24 and abs(y-PITCH_H/2) < 24 for x,y in points)

        if keeper_at(radar.teammates, our_end) and keeper_at(radar.opponents, their_end):
            return right
    return None


def throw_in(radar, previous, seconds):
    if not radar.controls_visible or previous is None or not .2 <= seconds <= .65:
        return None
    if not radar.ball or not previous.ball or not radar.selected:
        return None
    x, y = radar.ball
    if not 12 < x < PITCH_W-12 or min(y, PITCH_H-y) > 1.5:
        return None
    if dist(radar.ball, previous.ball) > 1.5 or dist(radar.ball, radar.selected) > 8:
        return None
    side = 1 if y < PITCH_H/2 else -1
    if nearest(radar.ball, radar.opponents) < 9:
        return None
    options = [(min(nearest(p, radar.opponents), 24)-.35*dist(radar.ball, p), p)
               for p in radar.teammates if 8 <= (p[1]-y)*side <= 37 and abs(x-p[0]) < 50]
    if options:
        return Play('throw-in', max(options)[1], 'Restart into space inside the touchline')
    return None


def read_radar(frame, *, read_restart=False):
    height, width = frame.shape[:2]
    if abs(width / height - WIDTH / HEIGHT) > 0.035:
        return Radar()
    if (width, height) != (WIDTH, HEIGHT):
        frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    # The training view has a pale pause tile and two dark pause bars.
    tile = frame[64:72, 2085:2100].mean()
    bars = frame[57:70, [2137, 2148]].mean()
    field = frame[180:855:18, 100:2240:18].astype(np.int16)
    r, g, b = field.transpose(2, 0, 1)
    if tile < 135 or bars > tile - 30 or np.mean((g > r + 13) & (g > b + 22)) < .43:
        return Radar()
    if not read_restart and frame[185:205, 1840:1900].mean() > 239 and frame[333:352, 1840:1900].mean() > 239:
        return Radar(phase='restart')

    pad = 5
    patch = frame[RADAR_Y-pad:RADAR_Y+PITCH_H+pad, RADAR_X-pad:RADAR_X+PITCH_W+pad]
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    yellow = (r > 190) & (g > 155) & (b < 85) & (r > g - 5)
    cyan = (r < 130) & (g > 180) & (b > 165) & (b > r + 65)
    blue = (b > 120) & (b > g + 20) & (g > r + 19) & (g < 184) & (r > 45)
    gray = (r >= 37) & (r <= 115) & (abs(r - g) <= 8) & (abs(g - b) <= 8)
    blue_points = dot_centers(blue, patch, pad)
    red = (r >= 114) & (r <= 226) & (r > g+44) & (r > b+43) & (abs(g-b) < 25)
    gray_points = dot_centers(gray | red, patch, pad)
    # White shirts have a solid pale disc. Erosion removes hollow marker rims.
    white_team = False
    if len(blue_points) >= 5 and len(gray_points) < 5:
        solid = (r > 130) & (np.ptp(patch, axis=2) <= 24)
        cores = cv2.erode(solid.astype(np.uint8), np.ones((5,5), np.uint8))
        whites = tuple((x-pad, y-pad) for (_, _, w, h, area), (x,y) in components(cores)
                       if 3 <= w <= 10 and 3 <= h <= 10 and 10 <= area <= 78
                       and not any(dist((x-pad,y-pad), pt) < 6 for pt in blue_points))
        if 5 <= len(whites) <= 11:
            gray_points = whites
            white_team = True
    if len(blue_points) < 4:
        red_points = dot_centers(red, patch, pad)
        pale = (r > 136) & (abs(r-g) <= 9) & (abs(g-b) <= 9)
        pale_points = tuple((x-pad, y-pad) for (_, _, w, h, area), (x, y) in components(pale)
                            if 8 <= w <= 14 and 8 <= h <= 14 and 51 <= area <= 145
                            and not any(dist((x-pad, y-pad), point) < 7 for point in red_points))
        red_training = len(red_points) >= 7 and len(blue_points) <= 1 and not match_scoreboard_visible(frame)
        if len(red_points) >= 5 and (len(pale_points) >= 5 or red_training):
            blue_points, gray_points = red_points, pale_points

    if os.environ.get('EFOOTBALL_RADAR_PROFILE') in ('red-dark', 'red-neutral'):
        # Event fixture Manchester red with a charcoal/blue Nottingham kit.
        if os.environ.get('EFOOTBALL_RADAR_PROFILE') == 'red-neutral':
            charcoal=(r>=35)&(r<98)&(g<108)&(abs(r-g)<15)&(abs(b-r)<20)
        else:
            charcoal=(r<114)&(g<123)&(b>g-10)&(b>=r+3)
        blue_points=dot_centers((r>=106)&(r<=238)&(r>g+33)&(r>b+28),patch,pad)
        gray_points=tuple(q for q in dot_centers(charcoal,patch,pad)
                          if not any(dist(q,other)<7 for other in blue_points))
        if not (5<=len(blue_points)<=11 and 5<=len(gray_points)<=11):
            return Radar()
    if os.environ.get('EFOOTBALL_RADAR_PROFILE') == 'gold-mint':
        # Explicit home-gold / away-mint preset. Never infer the user's side
        # from ring colour, and don't fall back to mismatched team identities.
        gold = (r > 145) & (g > 140) & (b >= 70) & (g-b > 15) & (abs(r-g) < 45)
        mint = (r > 104) & (g > 130) & (b > 105) & (g-r > 5) & (g-b < 38) & (b-r > -8)
        gray_points = pale_ring_centers(mint, pad)
        blue_points = tuple(p for p in pale_ring_centers(gold, pad)
                            if all(dist(p, q) > 7 for q in gray_points))
        if not (5 <= len(blue_points) <= 11 and 5 <= len(gray_points) <= 11):
            return Radar()
        white_team = False

    selected = None
    ball = find_ball(yellow, pad)
    active_cursor = has_selection_cursor(frame)
    cyan_icons = [(x-pad, y-pad) for (_, _, w, h, area), (x, y) in components(cyan)
                  if 11 <= w <= 23 and 11 <= h <= 23 and area >= 100]
    if len(cyan_icons) == 1 and active_cursor:
        selected = cyan_icons[0]
    joined = cv2.morphologyEx((yellow | cyan).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8))
    marks = [(x - pad, y - pad) for (_, _, w, h, area), (x, y) in components(joined)
             if 12 <= w <= 23 and 12 <= h <= 23 and area >= 120]
    if len(marks) == 1 and active_cursor and ball is not None and selected is None:
        x, y = marks[0]
        xx, yy = round(x + pad), round(y + pad)
        region = np.s_[max(0, yy-9):yy+10, max(0, xx-9):xx+10]
        if cyan[region].sum() >= 13 and dist(ball, (x, y)) < 2.8:
            selected = (x, y)
    # At a scored kickoff the yellow ball can obscure the cyan selection ring.
    # Require both teams in their own halves and a cyan marker at the centre.
    if selected is None and len(blue_points) >= 8 and len(gray_points) >= 8:
        center = (PITCH_W/2, PITCH_H/2)
        spot = np.s_[pad+69:pad+87, pad+123:pad+142]
        if (yellow[spot].sum() >= 12 and cyan[spot].sum() >= 16
                and (ball is None or dist(ball, center) <= 3) and match_scoreboard_visible(frame)):
            formation = Radar(blue_points, gray_points, ball=center)
            if kickoff_shape(formation, True) or kickoff_shape(formation, False):
                ball = selected = center
    visible = len(blue_points) >= 5
    if not visible:
        return Radar()
    if ball is None:
        return Radar(blue_points, gray_points, None, True, ball, selected)
    if selected is not None and dist(ball, selected) <= 4.5:
        blue_points = tuple(p for p in blue_points if dist(p, ball) >= 8)
        return Radar(blue_points, gray_points, ball, True, ball, selected, 'own')

    xx, yy = round(ball[0]+pad), round(ball[1]+pad)
    rim = patch[max(0, yy-7):yy+8, max(0, xx-7):xx+8]
    neutral = (np.ptp(rim, axis=2) <= 15) & (rim.max(axis=2) <= 145)
    opponent = any(dist(ball, p) < 8 for p in gray_points)
    opponent |= white_team and np.count_nonzero((rim.min(axis=2) > 135) & (np.ptp(rim, axis=2) < 25)) >= 60
    opponent |= int((rim.min(axis=2) >= 115).sum()) >= 34 and neutral.sum() >= 3
    return Radar(blue_points, gray_points, None, True, ball, selected, 'opponent' if opponent else 'loose')


def find_ball(yellow, pad):
    points = [(x, y) for (_, _, w, h, area), (x, y) in components(yellow)
              if 3 <= w <= 8 and 3 <= h <= 8 and 8 <= area <= 42]
    scores = []
    for x, y in points:
        support = sum(any(abs(px - (x+dx)) <= 2.7 and abs(py - (y+dy)) <= 2.7
                          for px, py in points) for dx in (-5, 5) for dy in (-5, 5))
        if support >= 2:
            scores.append((support, (x-pad, y-pad)))
    scores.sort(reverse=True)
    if scores and (len(scores) == 1 or scores[0][0] > scores[1][0]):
        return scores[0][1]
    return None


def pale_ring_centers(mask, pad):
    return tuple((x-pad, y-pad) for (_, _, w, h, area), (x, y) in components(mask)
                 if 6 <= w <= 15 and 6 <= h <= 15 and 15 <= area <= 145
                 and 0 <= x-pad <= PITCH_W and 0 <= y-pad <= PITCH_H)

def dot_centers(mask, patch, pad):
    points = []
    for (_, _, w, h, area), (x, y) in components(mask):
        if not (3 <= w <= 11 and 3 <= h <= 11 and 9 <= area <= 90):
            continue
        if not (0 <= x-pad <= PITCH_W and 0 <= y-pad <= PITCH_H):
            continue
        # A player icon has a pale rim around its colored center.
        xx, yy = round(x), round(y)
        ring = patch[max(0, yy-6):yy+7, max(0, xx-6):xx+7]
        if ring.size and np.count_nonzero(ring.min(axis=2) > 145) >= 10:
            points.append((x-pad, y-pad))
    return tuple(points)


def has_selection_cursor(frame):
    return next(selection_cursors(frame), None) is not None


def selection_cursors(frame):
    r, g, b = frame[145:861, 100:2240].transpose(2, 0, 1)
    mask = (r < 45) & (g > 206) & (b > 221)
    for (_, _, w, h, area), (x, y) in components(mask):
        if 13 <= w <= 32 and 12 <= h <= 31 and .37 <= area / (w*h) <= .76:
            yield round(x+100), round(y+145)


def ball_visible_at_feet(frame, *, cursors=None):
    for x, y in (selection_cursors(frame) if cursors is None else cursors):
        patch = frame[y+45:y+130, x-48:x+49]
        r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
        if np.mean((g > r+13) & (g > b+18)) < .45:
            continue
        white = (patch.min(axis=2) > 150) & (np.ptp(patch, axis=2) < 58)
        for (_, _, w, h, area), (cx, cy) in components(white):
            if 7 <= w <= 17 and 7 <= h <= 17 and .72 <= w/h <= 1.45 and .52 <= area/(w*h) <= .92:
                if 5 <= abs(cx-48) <= 41 and 24 <= cy <= 66:
                    return True
    return False


@dataclass(frozen=True)
class Play:
    kind: str
    target: Point
    reason: str
    receiver: Point | None = None
    direction: Point | None = None
    run_to: Point | None = None
    lane: tuple[Point, Point] | None = None
    arrival_seconds: float | None = None
    dash: bool = False


def estimate_heading(current, previous, seconds):
    if not current or not previous or not .16 <= seconds <= .65:
        return None
    dx, dy = current[0]-previous[0], current[1]-previous[1]
    travel = hypot(dx, dy)
    if not 3 <= travel <= min(18, 53*seconds):
        return None
    return dx/travel, dy/travel


def heading_arrow(heading):
    angle = atan2(heading[1], heading[0])
    return ('→','↘','↓','↙','←','↖','↑','↗')[round(angle/(pi/4)) % 8]


def defensive_lane_point(ball, target, defender, *, start=7, end=6):
    dx, dy = target[0]-ball[0], target[1]-ball[1]
    length = hypot(dx, dy)
    if length <= start+end:
        return (ball[0]+dx*.5, ball[1]+dy*.5)
    projection = ((defender[0]-ball[0])*dx + (defender[1]-ball[1])*dy)/length
    along = min(length-end, max(start, projection))/length
    return (ball[0]+dx*along, ball[1]+dy*along)


def center_back_mark(radar, attack_right=True):
    """Conservative positional fallback when a central back pair is readable."""
    if (radar.selected is None or radar.ball is None or len(radar.teammates)<7
            or len(radar.opponents)<5 or radar.phase not in ('loose','opponent')):
        return False,None
    side=1 if attack_right else -1
    gx=0 if attack_right else PITCH_W
    half=PITCH_H/2
    def depth(p):
        return (p[0]-gx)*side
    # The selected marker sometimes replaces its own teammate dot.
    mates=[p for p in radar.teammates if dist(p,radar.selected)>5]+[radar.selected]
    central=[p for p in mates if 12<=depth(p)<=116 and abs(p[1]-half)<=31]
    central.sort(key=depth)
    if len(central)<2:
        return False,None
    pair=central[:2]
    if (abs(depth(pair[0])-depth(pair[1]))>19 or abs(pair[0][1]-pair[1][1])<9
            or radar.selected not in pair):
        return False,None
    rivals=[p for p in radar.opponents if 2<=depth(p)<=min(106,depth(radar.ball)+13)
            and abs(p[1]-half)<=46]
    if not rivals:
        return True,None
    mates=pair
    if len(rivals)==1:
        if min(mates,key=lambda p:dist(p,rivals[0]))!=radar.selected:
            return True,None
        mark=rivals[0]
    else:
        # Assign two distinct runners rather than sending both backs to the closest one.
        assignment=min(((a,b) for a in rivals for b in rivals if a!=b),
                       key=lambda v:dist(mates[0],v[0])+dist(mates[1],v[1]))
        mark=assignment[mates.index(radar.selected)]
    dx=min(depth(radar.selected),max(5,depth(mark)-5))
    y=mark[1]
    mark_side=(gx+side*dx,y)
    if dist(radar.selected,mark_side)<4:
        return True,None
    return True,Play('cover',mark_side,'Stay goal-side of the assigned striker')


def choose_defense(radar, attack_right=True, *, can_switch=True, after_loss=False,
                   previous=None, sample_seconds=0, hunt_ball=False, protect_center=False):
    if not radar.controls_visible or radar.phase not in ('opponent', 'loose') or radar.selected is None or radar.ball is None:
        return None
    x, y = radar.ball
    sx, sy = radar.selected
    side = 1 if attack_right else -1
    goal_x = 0 if attack_right else PITCH_W
    gap = dist(radar.selected, radar.ball)
    goal_side = (x-sx)*side >= -3
    threat = abs(x-goal_x)
    goal = (goal_x, PITCH_H/2)
    keeper = abs(sx-goal_x) < 19 and abs(sy-PITCH_H/2) < 15
    outfield = [p for p in radar.teammates if abs(p[0]-goal_x) >= 19 and (x-p[0])*side >= -5]
    better = min(outfield, key=lambda p: dist(p, radar.ball), default=None)
    loose = radar.phase == 'loose'
    rival_distance = nearest(radar.ball, radar.opponents)
    advancing = bool(previous and previous.ball and .15 <= sample_seconds <= .5
                     and (previous.ball[0]-x)*side >= 4*sample_seconds
                     and dist(previous.ball,radar.ball) <= 42*sample_seconds)
    central_threat = (protect_center and threat <= 76 and abs(y-PITCH_H/2) <= 34
                      and (not loose or rival_distance <= 13 or advancing))
    if can_switch and better is not None:
        better_gap = dist(better, radar.ball)
        can_recover = loose and gap >= 24 and better_gap+11 < min(gap, rival_distance+8)
        can_press = hunt_ball and not loose and threat > 83 and better_gap <= 24 and better_gap+9 < gap
        if keeper or (can_recover or can_press) and not central_threat:
            return Play('switch', better, 'Get a closer goal-side outfielder onto the ball')
    if keeper:
        return None
    cover = any(6 <= (sx-p[0])*side < 42 and abs(p[1]-sy) < 31 for p in outfield)
    if loose and not -1 <= y <= PITCH_H+1:
        return None
    if central_threat:
        screen = defensive_lane_point(radar.ball, goal, radar.selected, start=8)
        offset = dist(radar.selected, screen)
        covered_by_other = lane_clearance(radar.ball, goal, tuple(p for p in outfield
                                                              if dist(p,radar.selected)>4)) <= 6
        if goal_side and gap <= 10 and (covered_by_other or offset < 5):
            return Play('press', radar.ball, 'Close the central shooter with cover in place')
        nearer = min(outfield, key=lambda p: dist(p,screen), default=None)
        if (can_switch and nearer is not None and offset >= 23 and dist(nearer,screen) <= 11
                and dist(nearer,screen)+15 < offset):
            return Play('switch', nearer, 'Select the goal-side defender covering the central shot')
        if offset >= 4:
            return Play('cover', screen, 'Close the central shot lane first',
                        lane=(radar.ball,goal), dash=offset >= 15)
        return None
    wide_threat = threat <= 58 and abs(y-PITCH_H/2) >= 34
    central_cover = any(abs(px-goal_x) < threat+9 and abs(py-PITCH_H/2) < 27
                        for px, py in radar.teammates if abs(px-goal_x) >= 18)
    if wide_threat and (not loose or rival_distance < 8):
        if goal_side and gap <= 22 and (central_cover or gap <= 12):
            return Play('press', radar.ball, 'Close down the winger before the cross')
        screen = defensive_lane_point(radar.ball, goal, radar.selected, end=max(6, dist(radar.ball, goal)-15))
        if goal_side and abs(sy-PITCH_H/2) >= 14 and dist((sx,sy),screen) > 3:
            return Play('cover', screen, 'Get between the ball and the goalmouth to block the cross',
                        lane=(radar.ball, goal))
    intercept = radar.ball
    if loose and previous and previous.ball and .18 <= sample_seconds <= .65:
        px, py = previous.ball
        dx, dy = (x-px)/sample_seconds, (y-py)/sample_seconds
        if 18 < hypot(dx, dy) < 120:
            intercept = (float(np.clip(x+.20*dx, 4, PITCH_W-4)),
                         float(np.clip(y+.20*dy, 2, PITCH_H-2)))
    if hunt_ball and threat > 55 and gap <= 32 and (goal_side or threat > 115):
        if loose and rival_distance > 9 and gap <= rival_distance+4:
            return Play('recover', intercept, 'Race the nearest opponent to the loose ball')
        if (not loose or rival_distance <= 9) and (cover or threat > 100 or gap <= 10):
            return Play('press', radar.ball, 'Close down a reachable carrier to win possession')
    # A white marker can disappear under the yellow ball. A sustained run
    # toward our box at dribbling speed calls for pressure, even without a dot.
    if (loose and previous and previous.ball and previous.phase in ('loose', 'opponent')
            and .18 <= sample_seconds <= .45 and 18 < threat < 123 and gap < 24
            and (goal_side or gap < 14) and nearest(radar.ball, radar.teammates) > 7):
        pace = dist(previous.ball, radar.ball) / sample_seconds
        closing = (previous.ball[0]-x)*side / sample_seconds
        if 4 < closing <= pace <= 23:
            return Play('press', radar.ball, 'Stop the advancing carrier before the box')
    if loose and goal_side and gap <= 18 and rival_distance <= 11 and (cover or threat > 93):
        return Play('press', radar.ball, 'Close down the contested ball with cover behind')
    # A carrier's marker often drops out under the ball. Inside the final
    # third, protect the goal side against a dribble-speed counter instead
    # of pulling the selected defender straight to a supposedly loose ball.
    if (loose and previous and previous.ball and previous.phase in ('loose', 'opponent')
            and .18 <= sample_seconds <= .45 and 10 < threat <= 76 and gap <= 36
            and nearest(radar.ball, radar.teammates) > 8):
        pace = dist(previous.ball, radar.ball) / sample_seconds
        retreat = (previous.ball[0]-x)*side / sample_seconds
        if 7 <= retreat <= pace <= 37:
            if goal_side and gap <= 13:
                return Play('press', radar.ball, 'Pressure a probable carrier at the edge of the box')
            screen = defensive_lane_point(intercept, goal, radar.selected, start=10)
            if dist(radar.selected, screen) >= 4:
                return Play('cover', screen, 'Protect the goal side of the advancing ball',
                            lane=(intercept, goal), dash=dist(radar.selected, screen) >= 15)
            return None
    if loose and 4 <= gap <= 30 and (gap+4 < rival_distance or (threat > 112 and gap < 13)):
        return Play('recover', intercept, 'Step into the path of the loose ball')
    trigger = cover or after_loss or abs(y-PITCH_H/2) > 49
    if not loose and goal_side and (gap <= 12 or (gap <= 22 and threat > 76 and trigger)):
        return Play('press', radar.ball, 'Close the ball down with the center covered' if cover else 'Press a reachable carrier')
    if loose and threat > 99 and rival_distance > 12 and gap > 24 and better is None:
        return None

    goal_target = defensive_lane_point(radar.ball, goal, radar.selected)
    goal_offset = dist(radar.selected, goal_target)
    goal_covered = lane_clearance(radar.ball, goal, outfield) <= 5
    candidates = []
    if (not loose or rival_distance < 17) and gap > 12 and (threat > 43 or goal_covered):
        # Leave a teammate in the shooting lane if the ball can already be struck at goal.
        available = [p for p in outfield if threat > 85 or lane_clearance(radar.ball, goal, (p,)) > 5]
        for ox, oy in radar.opponents:
            if not 11 < (x-ox)*side < 67 or abs(oy-y) > 58:
                continue
            receiver = (ox, oy)
            if lane_clearance(radar.ball, receiver, outfield) <= 5:
                continue
            point = defensive_lane_point(radar.ball, receiver, radar.selected)
            offset = dist(radar.selected, point)
            if offset < min(22, gap-6) and abs(point[1]-PITCH_H/2) < 47:
                danger = abs(ox-goal_x)+.35*abs(oy-PITCH_H/2)
                candidates.append((offset+.23*danger, point, receiver, None))
            elif can_switch and available and (goal_covered or goal_offset >= 6):
                closer = min(available, key=lambda p: dist(p, defensive_lane_point(radar.ball, receiver, p)))
                arrival = defensive_lane_point(radar.ball, receiver, closer)
                distance = dist(closer, arrival)
                if distance <= 15 and distance+14 < offset:
                    danger = abs(ox-goal_x)+.35*abs(oy-y)
                    candidates.append((distance+8+.23*danger, arrival, receiver, closer))
    if candidates:
        _, point, receiver, closer = min(candidates, key=lambda item: item[0])
        if closer:
            return Play('switch', closer, 'Select a defender closer to an uncovered passing lane',
                        lane=(radar.ball, receiver))
        if dist(radar.selected, point) < 4:
            return None
        return Play('intercept', point, 'Get between the ball and the likely receiver',
                    lane=(radar.ball, receiver))

    if can_switch and not loose and not goal_covered and goal_offset > 17 and outfield:
        closer = min(outfield, key=lambda p: dist(p, defensive_lane_point(radar.ball, goal, p)))
        arrival = defensive_lane_point(radar.ball, goal, closer)
        if dist(closer, arrival)+11 < goal_offset:
            return Play('switch', closer, 'Select a defender closer to the open shot lane', lane=(radar.ball, goal))
    if goal_offset >= 4:
        kind = 'match-up' if not loose and goal_side and gap <= 21 and threat < 90 else 'cover'
        return Play(kind, goal_target, 'Get between the ball and the center of goal', lane=(radar.ball, goal))
    return None


def lane_clearance(start, end, opponents):
    ax, ay = start
    vx, vy = end[0] - ax, end[1] - ay
    length_sq = vx*vx + vy*vy
    if not length_sq:
        return 0.0
    clearance = 40.0
    for x, y in opponents:
        fraction = ((x-ax)*vx + (y-ay)*vy) / length_sq
        if .12 <= fraction <= 1.03:
            clearance = min(clearance, hypot(x-ax-fraction*vx, y-ay-fraction*vy))
    return clearance


def nearest(point, others):
    return min((dist(point, p) for p in others), default=45)


def through_ball(radar, previous, seconds, side, recent):
    if previous is None or not .12 <= seconds <= .65 or len(radar.opponents) < 2:
        return None
    carrier = radar.carrier
    own_x = carrier[0]*side
    line = sorted((p[0]*side for p in radar.opponents), reverse=True)[1]
    goal = PITCH_W if side == 1 else 0
    options = []
    for runner in radar.teammates:
        progress = runner[0]*side-own_x
        if not 15 <= progress <= 88 or not 1 <= line-runner[0]*side <= 64:
            continue
        if nearest(runner, recent) < 12:
            continue
        matches = sorted((dist(runner, old), old) for old in previous.teammates)
        if not matches or matches[0][0] > 15 or (len(matches) > 1 and matches[1][0]-matches[0][0] < 3):
            continue
        _, old = matches[0]
        dx, dy = (runner[0]-old[0])/seconds, (runner[1]-old[1])/seconds
        if not 7 <= dx*side <= 54 or abs(dy) > 40 or (runner[0]-old[0])*side < 2.5:
            continue
        lead = (runner[0] + side*float(np.clip(dx*side*.62, 8, 22)),
                runner[1] + float(np.clip(dy*.45, -10, 10)))
        if (goal-lead[0])*side < 13 or not 9 <= lead[1] <= PITCH_H-9:
            continue
        clear = lane_clearance(carrier, lead, radar.opponents)
        space = nearest(lead, radar.opponents)
        if clear < 9 or space < max(13, dist(runner, lead)+3) or lane_clearance(runner, lead, radar.opponents) < 9:
            continue
        options.append((progress + min(space, 24) + .4*min(clear, 26), runner, lead))
    if options:
        _, runner, lead = max(options)
        return Play('through ball', lead, 'Lead an onside runner into space behind the defense', runner)
    return None


def choose_play(radar, attack_right=True, recent=(), *, previous=None, sample_seconds=0, allow_feint=False,
                allow_carry=True, allow_turn=True, allow_run=True):
    carrier = radar.carrier
    if not radar.controls_visible or carrier is None:
        return None
    x, y = carrier
    center = PITCH_H / 2
    side = 1 if attack_right else -1
    goal = (PITCH_W if attack_right else 0, center)
    remaining = abs(goal[0] - x)
    defenders = tuple(p for p in radar.opponents
                      if not (abs(p[0]-goal[0]) < 21 and abs(p[1]-center) < 16))
    own_third_pressure = PITCH_W-remaining < 82 and nearest(carrier, defenders) < 19
    shot_clearance = lane_clearance(carrier, goal, defenders)
    if remaining <= 55 and abs(y-center) <= 31 and shot_clearance >= 8 and remaining >= 9:
        keeper = min((p for p in radar.opponents if abs(p[0]-goal[0]) < 19 and abs(p[1]-center) < 15),
                     key=lambda p: abs(p[0]-goal[0]), default=None)
        if keeper is not None and remaining <= 42 and abs(keeper[1]-center) >= 4:
            corner = (goal[0], center - 6 if keeper[1] > center else center + 6)
            if lane_clearance(carrier, corner, defenders) >= 8:
                return Play('shoot', corner, 'Place the shot away from the displaced keeper')
        return Play('shoot', goal, 'Central shooting position with an open lane')

    through = None if own_third_pressure else through_ball(radar, previous, sample_seconds, side, recent)
    if through:
        return through

    if allow_feint and previous and previous.carrier and .12 <= sample_seconds <= .65 and 28 < remaining < 162:
        px, py = previous.carrier
        ahead = [(dx, dy) for ox, oy in defenders if 8 <= (dx := (ox-x)*side) <= 22 and abs(dy := oy-y) < 10]
        if 3 <= (x-px)*side <= 13 and abs(y-py) < 5 and len(ahead) == 1:
            forward = (x+side*24, y)
            if abs(ahead[0][1]) >= 8 and nearest(forward, defenders) >= 11 and lane_clearance(carrier, forward, defenders) >= 8:
                return Play('feint', forward, 'Try a Double Touch past the defender on our shoulder')
            exits = [(x, y-20), (x, y+20)]
            exit_point = max(exits, key=lambda p: nearest(p, defenders)-.16*abs(p[1]-center))
            if 12 < exit_point[1] < PITCH_H-12 and nearest(exit_point, defenders) >= 17:
                return Play('feint', exit_point, 'Try a Marseille turn into space beside the defender')

    choices = []
    for target in radar.teammates:
        tx, ty = target
        length = dist(carrier, target)
        if not 14 <= length <= 121 or abs(tx - (PITCH_W - goal[0])) < 21:
            continue
        clearance = lane_clearance(carrier, target, radar.opponents)
        space = min((dist(target, p) for p in radar.opponents), default=32)
        if clearance < (9 if own_third_pressure else 6) or space < (11 if own_third_pressure else 7):
            continue
        progress = (tx-x)*side
        score = 1.05*progress - .33*length + 1.1*min(space, 23) + .55*min(clearance, 26)
        if own_third_pressure:
            score += .3*min(25, abs(ty-center)) - .22*length
        toward_center = abs(y-center) - abs(ty-center)
        if remaining < 100:
            score += .5*toward_center
            if abs(goal[0]-tx) < 56 and abs(ty-center) < 31:
                score += 35
        angle = atan2(ty-y, tx-x)
        for other in radar.teammates:
            if other != target and 10 < dist(carrier, other) < length + 8:
                if cos(angle-atan2(other[1]-y, other[0]-x)) > .982:
                    score -= 19
        score -= 48 * sum(dist(p, target) < 13 for p in recent)
        reason = 'Forward pass into space' if progress > 9 else 'Recycle possession through a clear lane'
        if toward_center > 17 and remaining < 100:
            reason = 'Cutback toward the center'
        if allow_run and 58 < remaining < 128 and 11 <= progress <= 34 and length < 47 and clearance >= 13 and space >= 16:
            run_y = float(np.clip(y-12 if ty >= y else y+12, 10, PITCH_H-10))
            run_to = (x+side*29, run_y)
            if nearest(run_to, defenders) >= 15 and lane_clearance(carrier, run_to, defenders) >= 12:
                choices.append((score+9, Play('pass and go', target, 'Release the ball and run into the return lane',
                                              target, run_to=run_to)))
        choices.append((score, Play('pass', target, reason)))

    if allow_carry and remaining > 28 and nearest(carrier, radar.opponents) >= 13:
        for dy in (0, -18, 18):
            target = (x+side*24, float(np.clip(y+dy, 12, PITCH_H-12)))
            clear = lane_clearance(carrier, target, radar.opponents)
            space = nearest(target, radar.opponents)
            if clear < 17 or space < 17:
                continue
            inward = abs(y-center)-abs(target[1]-center)
            score = 53 + .65*min(clear, 28) + .46*inward - .11*abs(target[1]-center)
            score -= 6 * sum(dist(p, target) < 18 for p in recent)
            if 70 < remaining < 160 and clear >= 27 and space >= 30 and abs(y-center) > 22 and dy == 0:
                choices.append((score+4, Play('sprint', target, 'Acceleration into an open wide channel')))
            else:
                label = 'Dribble diagonally inside toward goal' if inward > 10 else 'Carry the ball through space'
                choices.append((score, Play('carry', target, label)))
    if abs(x-(PITCH_W-goal[0])) < 43 and nearest(carrier, defenders) < 12:
        outlet = [item for item in choices if item[1].kind == 'pass' and
                  (item[1].target[0]-x)*side > 6 and nearest(item[1].target, defenders) >= 14]
        if outlet:
            return max(outlet, key=lambda choice: choice[0])[1]
        return Play('clear', (x+side*69, 12 if y < center else PITCH_H-12),
                    'Clear the pressure near our goal')
    if not choices:
        return None
    best = max(choices, key=lambda choice: choice[0])[1]
    heading = radar.heading
    if heading and best.kind in ('carry', 'sprint'):
        dx, dy = best.target[0]-x, best.target[1]-y
        cosine = (dx*heading[0]+dy*heading[1])/hypot(dx, dy)
        if cosine < -.12 and allow_turn and nearest(carrier, defenders) > 26:
            return Play('turn', best.target, 'Turn into space before accelerating')
        if .0 < cosine < .95 and best.kind == 'carry':
            return Play('carry', best.target, best.reason, direction=heading)
    return best


class Reception:
    """Follow the intended teammate until the on-ball marker settles."""

    def __init__(self, origin, target, lead=None):
        self.origin = origin
        self.target = target
        self.previous = None
        self.stable = 0
        self.lead = lead
        self.observations = 0

    def observe(self, radar):
        self.observations += 1
        carrier = radar.carrier
        nearby = sorted((dist(p, self.target), p) for p in radar.teammates)
        if self.lead and self.observations <= 3 and (not nearby or nearby[0][0] > 7):
            # The intended runner can move several radar pixels during the long press.
            estimate = (.52*self.target[0]+.48*self.lead[0], .52*self.target[1]+.48*self.lead[1])
            fallback = sorted((dist(p, estimate), p) for p in radar.teammates)
            if fallback and fallback[0][0] < 8 and (len(fallback) == 1 or fallback[1][0] > fallback[0][0]+5):
                self.target = fallback[0][1]
                nearby = sorted((dist(p, self.target), p) for p in radar.teammates)
        if carrier is None or dist(carrier, self.origin) < 9:
            self.previous = None
            self.stable = 0
        else:
            if self.previous is not None and dist(carrier, self.previous) <= 7:
                self.stable += 1
            else:
                self.stable = 1
            self.previous = carrier
            if self.stable >= 2:
                if dist(carrier, self.target) <= 11 and not any(
                        dist(p, self.target) + 3 < dist(carrier, self.target) for p in radar.teammates):
                    return 'target'
                return 'other'
        if nearby and nearby[0][0] <= 7 and (len(nearby) == 1 or nearby[1][0] > nearby[0][0] + 4):
            # A selected receiver replaces its blue dot; freeze the last tracked position then.
            if carrier is None or dist(carrier, self.target) > 12:
                self.target = nearby[0][1]
        return None
