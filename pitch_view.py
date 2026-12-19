"""Close-control observations from the actual pitch crop, never the radar."""

from dataclasses import dataclass
from math import cos, hypot, radians

import cv2
import numpy as np

from tactics import HEIGHT, WIDTH, components, match_scoreboard_visible, selection_cursors


@dataclass(frozen=True)
class Touch:
    cursor: tuple
    ball: tuple


def read_touch(frame, *, allow_match=False, cursors=None):
    if frame.shape[:2] != (HEIGHT, WIDTH) or (not allow_match and match_scoreboard_visible(frame)):
        return None
    # Exclude menus and replays without the in-play pause tile and grass.
    tile = frame[64:72, 2085:2100].mean()
    bars = frame[57:70, [2137, 2148]].mean()
    field = frame[190:825:18, 120:2220:18].astype(np.int16)
    r, g, b = field.transpose(2, 0, 1)
    if tile < 135 or bars > tile - 30 or np.mean((g > r + 13) & (g > b + 22)) < .43:
        return None
    cursors = tuple(selection_cursors(frame) if cursors is None else cursors)
    if len(cursors) != 1:
        return None
    x, y = cursors[0]
    # Keep the entire feet region above the minimap, even near the lower edge.
    if x < 85 or x > WIDTH - 85 or y + 138 >= 855:
        return None
    crop = frame[y+74:y+138, x-60:x+61]
    neutral = crop.min(axis=2).astype(np.float32)
    # A roughly round bright core, excluding thin white stripes and selection rings.
    core = cv2.blur(neutral, (7, 7))
    surround = cv2.blur(neutral, (23, 23))
    score = core - surround
    score[(core < 151) | (np.ptp(crop, axis=2) > 38)] = 0
    score[:8] = score[-8:] = 0
    score[:, :8] = score[:, -8:] = 0
    peak = float(score.max())
    if peak < 46:
        return None
    iy, ix = np.unravel_index(score.argmax(), score.shape)
    remainder = score.copy()
    remainder[max(0,iy-9):iy+10, max(0,ix-9):ix+10] = 0
    if remainder.max() >= peak * .84:
        return None
    yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
    circle = (xx-ix)**2 + (yy-iy)**2 <= 25
    if np.count_nonzero(circle & (neutral >= max(145, core[iy, ix] - 28))) < 49:
        return None
    return Touch((x, y), (x-60+int(ix), y+74+int(iy)))


def pitch_motion(before, after, old, new):
    """Return camera-compensated cursor motion, or abstain on weak scenery matches."""
    def field(frame):
        return cv2.cvtColor(frame[180:820:2, 100:2240:2], cv2.COLOR_RGB2GRAY)

    first, second = field(before), field(after)
    h, w = first.shape
    mask = np.full((h, w), 255, np.uint8)
    x, y = (old.cursor[0]-100)//2, (old.cursor[1]-180)//2
    mask[max(0,y-38):min(h,y+87), max(0,x-85):min(w,x+86)] = 0
    points = cv2.goodFeaturesToTrack(first, 90, .02, 14, mask=mask)
    if points is None or len(points) < 10:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, winSize=(25,25), maxLevel=3)
    if moved is None or status is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(second, first, moved, None, winSize=(25,25), maxLevel=3)
    if back is None or back_status is None:
        return None
    usable = (status.ravel() == 1) & (back_status.ravel() == 1)
    usable &= np.linalg.norm((back-points).reshape(-1,2), axis=1) <= 1.25
    if usable.sum() < 10:
        return None
    transform, inliers = cv2.estimateAffinePartial2D(points[usable], moved[usable],
                                                    ransacReprojThreshold=2.0)
    if transform is None or inliers is None or inliers.sum() < max(9, .65 * usable.sum()):
        return None
    xa, ya = transform @ np.array([(old.cursor[0]-100)/2, (old.cursor[1]-180)/2, 1])
    return new.cursor[0] - (100+2*xa), new.cursor[1] - (180+2*ya)


def directed_carry(before, after, old, new, direction):
    if new is None:
        return False
    motion = pitch_motion(before, after, old, new)
    if motion is None:
        return False
    x, y = motion
    dx, dy = direction
    scale = hypot(dx, dy)
    forward = (x*dx+y*dy)/scale
    across = abs(x*dy-y*dx)/scale
    return 7 <= forward <= 180 and across <= .8*forward + 5


def solo_attack(*, controlled, safe_carry=None, loss_imminent=False,
                safe_pass=None, safe_clear=None):
    """Choose from options already verified on the pitch; None means abstain.

    A missing action means unverified, not dangerous. Loss must be an affirmative
    observation. Each option is its own already-checked Play object.
    """
    if not controlled:
        return None
    if safe_carry is not None:
        return safe_carry
    if not loss_imminent:
        return None
    if safe_pass is not None:
        return safe_pass
    return safe_clear


def pressure_move(carrier_motion, defender_offset, defender_motion, *, clean_touch, safe_exits):
    """Suggest a named test from camera-compensated ground motion.

    Positions are in local player heights, and velocities in heights/second.
    The caller must track the same defender across fresh frames and supply exits
    already checked for space. This function does not send or verify gestures.
    """
    if not clean_touch or not safe_exits or any(v is None for v in (carrier_motion, defender_offset, defender_motion)):
        return None
    ax, ay = carrier_motion
    rx, ry = defender_offset
    bx, by = defender_motion
    speed, gap, defender_speed = hypot(ax, ay), hypot(rx, ry), hypot(bx, by)
    if speed < .35 or defender_speed < .3 or not .55 <= gap <= 2.25:
        return None
    toward = -(rx*bx + ry*by)/(gap*defender_speed)
    close = (rx*(ax-bx) + ry*(ay-by))/gap
    if toward < .55 or close <= 0 or not .18 <= (gap-.35)/close <= 1:
        return None
    ahead = (ax*rx + ay*ry)/(speed*gap)
    opposed = -(ax*bx+ay*by)/(speed*defender_speed)
    head_on = min(ahead, opposed) >= cos(radians(20))
    angled = ahead >= cos(radians(70)) and not head_on
    if not (head_on or angled):
        return None

    exits = []
    for x, y in safe_exits:
        length = hypot(x, y)
        if not length:
            continue
        advance = (x*ax+y*ay)/(length*speed)
        sidestep = abs(ax*y-ay*x)/(length*speed)
        behind_press = -(x*bx+y*by)/(length*defender_speed)
        if advance >= .25 and sidestep >= .22 and (head_on or behind_press >= .4):
            exits.append((advance if head_on else behind_press, (x, y)))
    if not exits:
        return None
    _, direction = max(exits)
    return ('Double Touch' if head_on else 'Marseille turn', direction)


def local_press(frame, cursor, *, wide=False, kit="pale", track_gold=False):
    """Find local pale-shirt opponents for Spain (red) vs Argentina (pale).

    This is a drill-specific color cue, not player identity. Use short relative
    tracks and abstain at occlusion or when two candidates are ambiguous.
    Coordinates are normalized to 1440px and are relative to the carrier torso.
    """
    w, h = 1440, 665
    view = cv2.resize(frame, (w,h), interpolation=cv2.INTER_AREA)
    x, y = int(cursor[0]*w/WIDTH), int(cursor[1]*h/HEIGHT) + 35
    left, right = max(20,x-(285 if wide else 180)), min(w-30,x+330)
    top, bottom = max(120,y-(170 if wide else 110)), min(515,y+(152 if wide else 85))
    if right-left < 100 or bottom-top < 70:
        return ()
    region = view[top:bottom,left:right].astype(np.int16)
    r,g,b = region.transpose(2,0,1)
    pale = (r>116)&(g>128)&(b>143)&(g-r<58)&(b-g>=-12)&(b-g<54)
    shorts = (r<103)&(g<105)&(b>g+5)&(b>r+5)
    if kit=="red":
        pale=(r>94)&(r>g*1.48)&(r>b*1.21)
        shorts=(r>128)&(g>128)&(b>125)&(abs(r-g)<36)&(abs(g-b)<45)
    if kit=="blue":
        pale=(b>96)&(b>r+32)&(b>g+18)&(g>36)
        shorts=(b>80)&(b>r+23)&(b>g+12)
    if kit=="yellow":
        if track_gold:
            # Gold loses saturation as players turn into the stadium light.
            # Keep the shorts check and use this only to join short tracks.
            pale=(r>119)&(g>105)&(b<194)&(r+12>=g)&(g>b+9)
        else:
            pale=(r>135)&(g>105)&(b<120)&(r+18>=g)&(g>b+22)
        shorts=(r<100)&(g<105)&(b>g+4)&(b>r+4)
    connected = cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    found = []
    for (_,_,bw,bh,area),(cx,cy) in components(connected):
        if not (4<=bw<=36 and 5<=bh<=38 and 18<=area<=700 and .26<=bw/bh<=2.3):
            continue
        cx,cy=round(cx),round(cy)
        dx,dy=left+cx-x,top+cy-y
        evidence=shorts[cy+3:cy+22,max(0,cx-10):cx+11].sum()
        if kit=="blue":
            around=region[max(0,cy-9):cy+12,max(0,cx-17):cx+18]
            ar,ag,ab=around.transpose(2,0,1)
            if not around.size or ((ag>ar+10)&(ag>ab+12)).mean()<.37:
                continue
        if evidence<4 or (abs(dx)<22 and abs(dy)<43):
            continue
        point=(float(dx),float(dy))
        if not any(hypot(dx-u,dy-v)<(20 if track_gold and kit=="yellow" else 16) for u,v in found):
            found.append(point)
    return tuple(found)


def cut_from_press(previous, current, dt, attack_right=True):
    """Pick an escape side only when a uniquely tracked threat is closing ahead."""
    if not .06 <= dt <= .32:
        return None
    side = 1 if attack_right else -1
    threats = sorted(((hypot(x,y),x,y) for x,y in current
                      if 35<=side*x<=175 and abs(y)<=62))
    if not threats:
        return None
    dist,x,y=threats[0]
    if len(threats)>1 and threats[1][0]-dist<18:
        return None
    old = sorted((hypot(x-u,y-v),u,v) for u,v in previous)
    if not old or old[0][0]>45 or (len(old)>1 and old[1][0]-old[0][0]<12):
        return None
    _,u,v=old[0]
    speed=(abs(u)-abs(x))/dt
    if speed<35 or speed>360:
        return None
    time_to_pressure=(side*x-28)/speed
    if not .18<=time_to_pressure<=.9:
        return None
    anticipated_y = y + (y-v)/dt*min(time_to_pressure,.25)
    away = -1 if anticipated_y>=0 else 1
    if any(0<side*px<160 and 10<away*py<90 for px,py in current
           if hypot(px-x,py-y)>16):
        return None
    return away
