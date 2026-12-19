"""Pilot that accepts only a masked broadcast-pitch image as gameplay input."""
from collections import deque
from dataclasses import dataclass
from math import hypot
from time import monotonic

import cv2
import numpy as np

from match_simple_ai import continuous_press, tutorial_feint, visible_markers
from pitch_view import Touch, local_press, pitch_motion, read_touch
from press_timing import plan_skill, time_to_pressure
from simple_attack import find_spot, lane_gap, pitch_players
from tactics import ball_visible_at_feet, components, selection_cursors

WIDTH, HEIGHT = 2340, 1080
FIELD_BOTTOM = 855


@dataclass(frozen=True)
class Action:
    kind: str
    vector: tuple[float,float] = (0.,0.)
    reason: str = ''


def pitch_pixels(frame):
    image=frame.copy()
    image[FIELD_BOTTOM:]=0
    return image


def open_view(frame):
    tile=frame[64:72,2085:2100].mean()
    bars=frame[57:70,[2137,2148]].mean()
    r,g,b=frame[190:825:18,120:2220:18].astype(np.int16).transpose(2,0,1)
    return tile>=135 and bars<tile-30 and ((g>r+13)&(g>b+22)).mean()>=.43


def restart_view(frame):
    upper=frame[184:216,1850:1930].mean()
    lower=frame[350:392,1850:1930].mean()
    return upper>226 and lower>226


def goal_net_view(frame):
    """Behind-keeper camera: centered aiming stripe and visible net in the foreground."""
    r,g,b=frame[270:740:3,1040:1310:3].astype(np.int16).transpose(2,0,1)
    line=(r<100)&(g>130)&(b>125)&(g>r+55)&(b>r+55)
    tall=any(h>=85 and w>=4 for (_,_,w,h,_),_ in components(line))
    mesh=frame[740:840:2,435:1335:2].astype(np.int16)
    white=(mesh.min(axis=2)>155)&(np.ptp(mesh,axis=2)<40)
    return tall and .055<=white.mean()<=.64


def goal_keeper_cursor(frame, attack_right):
    """Reject sideline and shirt-name graphics during the wide goal-kick view."""
    located=[]
    for x,y in selection_cursors(frame):
        at_own_goal=(x<.43*WIDTH) if attack_right else (x>.57*WIDTH)
        if not at_own_goal or not 270<=y<=650 or not 30<=x<WIDTH-30:
            continue
        r,g,b=frame[y+25:y+86,x-22:x+23].astype(np.int16).transpose(2,0,1)
        black=(r<85)&(g<87)&(b<88)&(abs(r-g)<19)&(abs(r-b)<23)
        grass=(g>r+10)&(g>b+16)
        if black.sum()>=35 and grass.mean()>=.16:
            located.append((x,y))
    return located[0] if len(located)==1 else None


def central_restart(frame,cursor):
    x,y=cursor
    if abs(x-WIDTH/2)>150 or not 365<=y<=545:
        return False
    def stripe(a,b):
        r,g,k=frame[a:b,x-66:x+70].astype(np.int16).transpose(2,0,1)
        w=(r>150)&(g>150)&(k>135)&(abs(r-k)<38)
        profile=w.mean(axis=0)
        return float(profile.max()),int(profile.argmax())+x-66
    top,tx=stripe(235,405)
    bottom,bx=stripe(675,835)
    return top>=.65 and bottom>=.38 and abs(tx-bx)<=55


def reacquire_red(frame, origin, *, kit="red"):
    x,y=map(round,origin)
    if not 82<=x<=WIDTH-82 or not 170<=y<=695:
        return None
    zone=frame[y+10:y+112,x-67:x+68].astype(np.int16)
    r,g,b=zone.transpose(2,0,1)
    mask=((r>100)&(r>g+34)&(r>b+24)) if kit=="red" else ((b>95)&(b>r+32)&(b>g+23))
    candidates=[]
    for (_,_,w,h,area),(cx,cy) in components(mask):
        if not (5<=w<=39 and 8<=h<=53 and 27<=area<=620):
            continue
        dx,dy=cx-67,cy-43
        if hypot(dx,dy)<=56:
            candidates.append((hypot(dx,dy), (round(x+dx),round(y+dy))))
    candidates.sort()
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<20):
        return None
    return candidates[0][1]


def visible_ball(frame,cursor):
    """A unique round ball-sized highlight on grass near the selected player."""
    x,y=cursor
    reduced=cv2.resize(frame,(1170,540),interpolation=cv2.INTER_AREA)
    x0=max(25,x//2-166); x1=min(1140,x//2+166)
    y0=max(100,y//2-79); y1=min(FIELD_BOTTOM//2,y//2+154)
    if x1-x0<40 or y1-y0<40:
        return None
    patch=reduced[y0:y1,x0:x1].astype(np.int16)
    white=(patch.min(axis=2)>176)&(np.ptp(patch,axis=2)<34)
    candidates=[]
    for (_,_,w,h,area),(cx,cy) in components(white):
        ix,iy=int(cx),int(cy)
        if not (3<=w<=9 and 3<=h<=9 and .7<=w/h<=1.4 and .57<=area/(w*h)<=.91):
            continue
        body=patch[max(0,iy-8):iy+9,max(0,ix-8):ix+9]
        r,g,b=body.transpose(2,0,1)
        if ((g>r+12)&(g>b+15)).mean()<.61:
            continue
        candidates.append((2*(x0+cx),2*(y0+cy)))
    return candidates[0] if len(candidates)==1 else None


def midrange_ball(frame,cursor):
    """Closer camera: confirm a round highlight, not the old near-marker cue."""
    x,y=cursor
    # Resize only the working crop so the second look stays cheap.
    x0=max(50,(x-345)//2*2);x1=min(WIDTH-50,(x+345)//2*2)
    y0=max(200,(y+50)//2*2);y1=min(FIELD_BOTTOM,(y+310)//2*2)
    if x1-x0<40 or y1-y0<40:
        return None
    patch=cv2.resize(frame[y0:y1,x0:x1],((x1-x0)//2,(y1-y0)//2),
                     interpolation=cv2.INTER_AREA).astype(np.int16)
    white=(patch.min(axis=2)>176)&(np.ptp(patch,axis=2)<39)
    found=[]
    for (_,_,w,h,area),(cx,cy) in components(white):
        if not (8<=w<=15 and 8<=h<=15 and .73<=w/h<=1.36 and .55<=area/(w*h)<=.98):
            continue
        bx,by=x0+2*cx,y0+2*cy
        ix,iy=int(cx),int(cy)
        r,g,b=patch[max(0,iy-8):iy+9,max(0,ix-8):ix+9].transpose(2,0,1)
        near=abs(bx-x)<=44 and 85<=by-y<=180
        if ((g>r+12)&(g>b+15)).mean()>=(.29 if near else .58):
            found.append((bx,by))
    return found[0] if len(found)==1 else None


def midrange_possession(ball,cursor,mates,rivals):
    if ball is None:
        return 'unknown'
    x,y=cursor
    bx,by=ball
    dx,dy=bx-x,by-y
    # Compare against shirt coordinates projected by pitch_players, which retain
    # their old origin; use the calibrated marker-to-feet geometry for our player.
    q=(dx*1024/WIDTH,(dy-90)*472/HEIGHT+5)
    theirs=min((hypot(q[0]-u,q[1]-v) for u,v in rivals),default=999.)
    teammates=min((hypot(q[0]-u,q[1]-v) for u,v in mates),default=999.)
    close=abs(dx)<=44 and 85<=dy<=180
    if close:
        return 'own'
    # A controlled touch can sit well outside the old marker-centered box.
    # Extend only when visible opponents are clearly farther from the ball.
    ours=hypot(dx*1024/WIDTH,(dy-135)*472/HEIGHT)
    if (rivals and abs(dx)<=126 and 96<=dy<=185 and ours<=59
            and theirs>=ours+30 and teammates>=ours+16):
        return 'own'
    if theirs<=42 and theirs+8<=teammates and hypot(dx,dy-135)<=255:
        return 'rival'
    return 'unknown'


def consecutive_control(previous,at,cursor,ball):
    if previous is None or ball is None:
        return False
    old_at,old_cursor,old_ball=previous
    if not .04<=at-old_at<=.30 or hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])>67:
        return False
    drift=(ball[0]-cursor[0]-(old_ball[0]-old_cursor[0]),
           ball[1]-cursor[1]-(old_ball[1]-old_cursor[1]))
    return hypot(*drift)<=36


def midrange_control(previous, confirmed, at, cursor, ball, state):
    """Reacquire after a dropped frame only on a fresh, matching ball sighting."""
    return state=='own' and (consecutive_control(previous,at,cursor,ball)
                             or consecutive_control(confirmed,at,cursor,ball))


def recent_pressure_blockers(sample,at,cursor,fresh):
    """One short conservative hold: remembered shirts can only veto movement."""
    if sample is None:
        return ()
    stamp,prior,positions=sample
    dx,dy=cursor[0]-prior[0],cursor[1]-prior[1]
    if not 0<at-stamp<=.22 or hypot(dx,dy)>36:
        return ()
    moved=tuple((u-dx*1024/WIDTH,v-dy*1024/WIDTH)
                for u,v in positions if hypot(u,v)<=105)
    return tuple((u,v) for u,v in moved if not any(hypot(u-a,v-b)<23 for a,b in fresh))


def opponent_ball_delta(frame,cursor,mates,rivals):
    ball=visible_ball(frame,cursor)
    if ball is None:
        return None
    bx,by=ball
    dx,dy=bx-cursor[0],by-(cursor[1]+90)
    # Treat a highlight as actionable only when it is on the grass at a
    # detected opposing player's feet and not nearer our own shirt.
    q=(dx*1024/WIDTH,dy*472/HEIGHT+5)
    their=min((hypot(q[0]-u,q[1]-v) for u,v in rivals),default=999.)
    ours=min((hypot(q[0]-u,q[1]-v) for u,v in mates),default=999.)
    if their>20 or their+5>ours or hypot(dx,dy)>225:
        return None
    return dx,dy


def pressure_pass_clearance(target, rivals):
    """Safety margin against a defender stepping into the pass before it arrives."""
    x,y=target
    d=hypot(x,y)
    margin=1000.
    for u,v in rivals:
        along=max(.08,min(1.,(x*u+y*v)/(d*d)))
        gap=hypot(u-x*along,v-y*along)
        # Bounded screen-space allowance, not a prediction of actual metres.
        reach=min(56.,25.+.12*max(0.,d*along-30.))
        margin=min(margin,gap-reach,hypot(x-u,y-v)-max(35.,reach))
    return margin


def visible_pass_lanes(mates,rivals,*,goal_kick=False,maximum=365):
    """Draw a small set of actual on-camera teammate options, not commands."""
    choices=[]
    for x,y in mates:
        d=hypot(x,y)
        if not 36<=d<=(230 if goal_kick else maximum) or (goal_kick and x< -14):
            continue
        clear=pressure_pass_clearance((x,y),rivals)>=28
        choices.append((clear,x-.20*abs(y),(x,y)))
    choices.sort(reverse=True)
    return tuple((v,ok and bool(rivals)) for ok,_,v in choices[:4])


def restart_corridor_clear(scene,ball,target,kit):
    """No tracker-only 'clear' guess: inspect the visible short goal-kick corridor."""
    if kit not in ('yellow','red','blue','pale'):
        return False
    for amount in (.22,.37,.52,.67,.82,.97):
        x=round(ball[0]+target[0]*WIDTH/1024*amount)
        y=round(ball[1]+target[1]*HEIGHT/472*amount)
        if not 38<x<WIDTH-38 or not 210<y<FIELD_BOTTOM-28:
            return False
        patch=scene[y-22:y+23,x-30:x+31].astype(np.int16)
        r,g,b=patch.transpose(2,0,1)
        grass=(g>r+9)&(g>b+13)
        if kit=='yellow': shirt=(r>145)&(g>118)&(b<106)&(r+18>=g)
        elif kit=='red': shirt=(r>115)&(r>g+40)&(r>b+25)
        elif kit=='blue': shirt=(b>105)&(b>r+32)&(b>g+18)
        else: shirt=(r>145)&(g>145)&(b>145)&(np.ptp(patch,axis=2)<44)
        if grass.mean()<.42 or shirt.mean()>.04:
            return False
    return True


def best_outlet(mates,rivals,facing,under_pressure,*,goal_kick=False):
    options=[]
    for x,y in mates:
        d=hypot(x,y)
        if not 34<=d<=(230 if goal_kick else 430):
            continue
        if goal_kick and x< -14:
            continue
        if not under_pressure and not goal_kick and x<44:
            continue
        if facing is not None and (facing[0]*x+facing[1]*y)/d<.51:
            continue
        receive=min((hypot(x-u,y-v) for u,v in rivals),default=1000.)
        gap=lane_gap((x,y),rivals)
        if receive<35 or gap<25:
            continue
        if under_pressure and not goal_kick:
            margin=pressure_pass_clearance((x,y),rivals)
            if margin<0:
                continue
            score=.7*min(margin,90)+.18*min(receive,125)+.12*x-.06*d
        else:
            score=min(receive,90)*.27+min(gap,80)*.32
            score+=(-.28*d+.13*x) if goal_kick else .38*x
        options.append((score,(x,y)))
    return max(options)[1] if options else None


def reception_route(ways, mates, opponents):
    """Use a small touch away from a visible defender in front of the receiver."""
    threats=[(u,v) for u,v in opponents if u>=55 and abs(v)<=.48*u and hypot(u,v)<=190]
    if not threats:
        return None
    px,py=min(threats,key=lambda t:hypot(*t))
    # The main body can fragment into a near-center cue and stronger
    # adjacent cues. Prefer a consistent side across the front pocket.
    side_cues=sorted(v for u,v in opponents
                     if px-22<=u<=px+46 and abs(v-py)<=47)
    if len(side_cues)>=3:
        py=side_cues[len(side_cues)//2]
    options=[]
    for x,y in ways:
        if not -8<=x<=40 or not 30<=abs(y)<=64:
            continue
        if y*py>0 and abs(py)>12:
            continue
        target=(x*.72,y*.72)
        if lane_gap(target,opponents)<30:
            continue
        if hypot(px-target[0],py-target[1])<.90*hypot(px,py):
            continue
        shifted=tuple((u-target[0],v-target[1]) for u,v in opponents)
        receivers=tuple((u-target[0],v-target[1]) for u,v in mates)
        room=min((hypot(u,v) for u,v in shifted),default=200)
        outlet=best_outlet(receivers,shifted,None,True)
        options.append((min(room,82)+(.3*x if outlet is not None else .05*x)
                        +(.12*abs(y) if abs(py)>12 else 0.),target))
    return max(options)[1] if options else None


def reception_press(close, earlier, ball, dt):
    """Confirm an approaching front defender with a short two-frame baseline."""
    if not .10<=dt<=.38 or ball is None or hypot(*ball)>18:
        return None
    options=[]
    for u,v in close:
        gap=hypot(u,v)
        if not 49<=gap<=76 or u<.88*gap or hypot(u-ball[0],v-ball[1])<32:
            continue
        matched=[(x,y) for x,y in earlier if abs(v-y)<=14 and 6<=x-u<=27 and x>=.86*hypot(x,y)]
        if not matched:
            continue
        # Several fragments from one body are allowed, but not two neighbors.
        if max(x for x,y in matched)-min(x for x,y in matched)>15:
            continue
        options.append((u,v))
    return options[0] if len(options)==1 else None


def reception_body_press(close, bodies, previous, ball, dt):
    """Recover one briefly missing shirt from the same closing body track."""
    if close or not .10<=dt<=.34:
        return None
    front=tuple((u,v) for u,v in bodies if 49<=u<=76 and -19<=v<=25)
    return reception_press(front,previous,ball,dt)


def advancing_pressure(close, bodies, previous, ball, dt):
    """Earlier open-play trigger: one body closing with time left to move."""
    if not .11<=dt<=.34 or ball is None or hypot(*ball)>17:
        return None
    current=close or tuple((x,y) for x,y in bodies if -17<=y<=24)
    options=[]
    for x,y in current:
        d=hypot(x,y)
        ball_gap=hypot(x-ball[0],y-ball[1])
        if not 54<=d<=84 or x<.91*d or not 44<=ball_gap<=84:
            continue
        tracked=[(u,v) for u,v in previous
                 if 9<=u-x<=44 and abs(v-y)<=14 and u>=.87*hypot(u,v)]
        if not tracked:
            continue
        u,v=min(tracked,key=lambda p:hypot(p[0]-x,p[1]-y))
        gain=hypot(u-ball[0],v-ball[1])-ball_gap
        if gain<=7 or not .12<=(ball_gap-30)*dt/gain<=.51:
            continue
        options.append((x,y))
    return options[0] if len(options)==1 else None


def shoulder_cover(opponents, previous, dt):
    """Project a nearby side defender who is catching up from behind."""
    if not .08<=dt<=.34:
        return ()
    predicted=[]
    for x,y in opponents:
        if not -68<=x<=-14 or not 18<=abs(y)<=65 or hypot(x,y)>77:
            continue
        old=[(u,v) for u,v in previous if 5<=x-u<=26 and abs(y-v)<=14]
        if not old:
            continue
        u,v=min(old,key=lambda point:hypot(x-point[0],y-point[1]))
        ahead=x+min(47.,(x-u)*.42/dt)
        if ahead>=-18:
            predicted.append((ahead,y+max(-10.,min(10.,(y-v)*.20/dt))))
    return tuple(predicted)


def reception_skill_obstacles(opponents, close, previous):
    """Reject a one-frame cursor-arrow fragment, not a persistent covering shirt."""
    return tuple((x,y) for x,y in opponents
                 if not (21<=x<=40 and 16<=abs(y)<=29
                         and not any(hypot(x-u,y-v)<13 for u,v in close)
                         and not any(hypot(x-u,y-v)<37 for u,v in previous)))


def reception_opponents(mates, rivals, kits):
    # Shirt cues win; don't treat a teammate's nearby name pixels as a second
    # opponent or the tags immediately above the selected player as traffic.
    bodies=tuple((u,v) for u,v in rivals if not (abs(u)<42 and -58<v<-34)
                 and not any(hypot(u-x,v-y)<16 for x,y in mates))
    return nearby_obstacles(bodies,kits,radius=420)


def goal_side_cover(delta):
    if hypot(*delta)>230:
        return None
    dx,dy=delta
    goalward=min(0.,dx-32)
    across=dy*.72
    if abs(goalward)<13 and abs(across)<12:
        return None
    return (goalward,across)


def intercept_lane(delta, previous, dt, *, home_axis_y=None):
    """Aim to meet the carrier goal-side, not to follow alongside."""
    base=goal_side_cover(delta)
    if not .10<=dt<=.42 or hypot(*delta)>225:
        return base
    dx,dy=delta
    px,py=previous
    closing=dx-px<=-8
    if home_axis_y is None and not closing:
        return base
    if home_axis_y is not None and not -450<=home_axis_y<=450:
        return base
    # Move across before the forward run reaches us. A visible goal-axis
    # landmark takes precedence over an uncertain sideways extrapolation.
    if home_axis_y is None:
        across=dy+max(-27.,min(27.,(dy-py)*.23/dt))
    else:
        across=dy+.30*(home_axis_y-dy)
    if dx>=52 and abs(across)>21:
        goalward=0.
    else:
        goalward=min(0.,dx-(55 if closing else 43))
    if abs(goalward)<13 and abs(across)<12:
        return None
    return (goalward,across)


def pressure_vector(delta, previous, dt, *, home_axis_y=None):
    cover=intercept_lane(delta,previous,dt,home_axis_y=home_axis_y)
    if cover is not None:
        return cover
    # Already square and goal-side: step toward the confirmed ball, rather than
    # dropping the press merely because the covering lane requires no correction.
    dx,dy=delta
    return delta if dx>=0 and 8<=hypot(dx,dy)<=160 else None


def carry_cover(previous, at, cursor):
    """Bridge one missed ball frame, only on the same visible defender."""
    if previous is None:
        return None
    stamp,old_cursor,vector=previous
    if at-stamp>.32 or hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])>48:
        return None
    return vector


def regain_evidence(touch, visible, opposing):
    """Require the feet and wider grass reads to agree on the same ball."""
    return (touch is not None and visible is not None and opposing is None
            and hypot(visible[0]-touch.ball[0],visible[1]-touch.ball[1])<=12)


def ownership_evidence(touch, weak_touch, nearby_rivals, attack_right, *, just_defended=False):
    """Do not treat a bright sock or the opponent's ball as our next touch."""
    if touch is None:
        return weak_touch and not just_defended and all(hypot(x,y)>60 for x,y in nearby_rivals)
    x,y=touch.cursor
    bx,by=touch.ball
    p=((bx-x)*(1 if attack_right else -1)*1024/WIDTH,(by-y-90)*472/HEIGHT)
    own_distance=hypot(*p)
    return not any(hypot(p[0]-u,p[1]-v)+9<own_distance for u,v in nearby_rivals)


def horizontal_feint_cue(previous, current, steer, *, same_player, dt):
    """Confirm a straight attacking touch without guessing a precise body angle."""
    if not same_player or previous is None or current is None or steer is None or not .08<=dt<=.35:
        return None
    if steer[0]<70 or abs(steer[1])>steer[0]*.45:
        return None
    if not all(21<=x<=45 and 78<=y<=115 for x,y in (previous,current)):
        return None
    return (1.,0.)


def marked_head_on(previous, current, facing):
    """A square defender can hold his ground while the carrier advances."""
    if facing is None or facing[0]<.60:
        return None
    eligible=[]
    for x,y in current:
        d=hypot(x,y)
        if not 38<=d<=82 or (facing[0]*x+facing[1]*y)/d<.88:
            continue
        pred=sorted((hypot(x-u,y-v),hypot(u,v)) for u,v in previous)
        if not pred or pred[0][0]>28 or pred[0][1]+6<d:
            continue
        if len(pred)>1 and pred[1][0]-pred[0][0]<10:
            continue
        if not any(hypot(x-u,y-v)<18 for _,(u,v) in eligible):
            eligible.append((d,(x,y)))
    eligible.sort()
    return eligible[0][1] if eligible and (len(eligible)==1 or eligible[1][0]-eligible[0][0]>=14) else None


def nearby_obstacles(wide, close, *, radius=330):
    """Always let a verified local opponent block an otherwise empty lane."""
    result=[p for p in wide if hypot(*p)<radius]
    for x,y in close:
        if not any(hypot(x-a,y-b)<14 for a,b in result):
            result.append((x,y))
    return tuple(result)


def pitch_line_motion(before, after, old_cursor, cursor):
    """Camera pan fallback from bright pitch lines, excluding HUD and stands."""
    def mask(frame):
        crop=cv2.resize(frame[260:808,220:2200],(495,137),interpolation=cv2.INTER_AREA)
        return ((crop.min(axis=2)>158)&(np.ptp(crop,axis=2)<33)).astype(np.float32)
    (dx,dy),confidence=cv2.phaseCorrelate(mask(before),mask(after))
    if confidence<.22 or abs(dx)>24 or abs(dy)>12:
        return None
    return ((cursor[0]-old_cursor[0]-4*dx)*1024/WIDTH,
            (cursor[1]-old_cursor[1]-4*dy)*1024/WIDTH)


def cover_closes_route(press, step, destination, rivals):
    """Allow the covering shirt time to step in during the skill and exit."""
    cover=tuple((x,y) for x,y in rivals
                if x>=-18 and hypot(x,y)<=140 and hypot(x-press[0],y-press[1])>=19
                and not (x<0 and abs(y)>=18 and y*destination[1]<0))
    if not cover:
        return False
    sx,sy=step
    if hypot(sx,sy)>1 and lane_gap(step,cover)<39:
        return True
    remaining=(destination[0]-sx,destination[1]-sy)
    return lane_gap(remaining,tuple((x-sx,y-sy) for x,y in cover))<41


def midrange_diagonal(ways,rivals):
    """Leave a forward blocker room for the closing step before steering."""
    front=[(x,y) for x,y in rivals if 60<=x<=145 and abs(y)<=53]
    if not front or lane_gap((135,0),front)>=58:
        return None
    x,y=min(front,key=lambda p:hypot(*p))
    choices=[]
    for dx,dy in ways:
        if dx<62 or abs(dy)<37 or (abs(y)>=10 and dy*y>=0):
            continue
        gap=lane_gap((dx,dy),rivals)
        if gap>=42:
            choices.append((dx+.45*min(90.,gap)-.12*abs(dy),(dx,dy)))
    return max(choices)[1] if choices else None


def open_sprint_lane(ways, rivals, ball, facing=None):
    """A short sprint is for controlled touches and visibly clear grass."""
    if ball is None or hypot(*ball)>14 or not rivals or any(hypot(*p)<78 for p in rivals):
        return None
    routes=[]
    for x,y in ways:
        if x<82 or abs(y)>.68*x:
            continue
        if facing is not None and (x*facing[0]+y*facing[1])/hypot(x,y)<.78:
            continue
        runway=(1.18*x,1.18*y)
        gap=lane_gap(runway,rivals)
        if gap>=55:
            routes.append((x+.3*min(95.,gap)-.2*abs(y),(x,y)))
    return max(routes)[1] if routes else None


def matchup_escape(ways, rivals, previous, carrier_delta, dt):
    """Choose a visible diagonal against a uniquely tracked, pacing defender."""
    if not .12<=dt<=.38 or carrier_delta[0]<7:
        return None
    tracks=[]
    for x,y in rivals:
        if hypot(x,y)>160:
            continue
        matches=[(u,v) for u,v in previous if hypot(x-u,y-v)<=32]
        if len(matches)!=1:
            tracks.append((x,y,0.,0.))
            continue
        u,v=matches[0]
        if sum(hypot(a-u,b-v)<=32 for a,b in rivals)!=1:
            tracks.append((x,y,0.,0.))
            continue
        vx=(x-u+carrier_delta[0])*.34/dt
        vy=(y-v+carrier_delta[1])*.34/dt
        scale=min(1.,38/max(1.,hypot(vx,vy)))
        tracks.append((x,y,vx*scale,vy*scale))
    pacing=[(x,y) for x,y,vx,vy in tracks if 30<=x<=116 and abs(y)<=48
            and hypot(x,y)>=59 and vx>=6]
    if len(pacing)!=1:
        return None
    # A closing poke belongs to the skill branch, not a blind dash.
    if any(hypot(x,y)<56 for x,y in rivals):
        return None
    def gap(dx,dy):
        return min((hypot((dx-vx)*t-x,(dy-vy)*t-y)
            for x,y,vx,vy in tracks for t in (.25,.5,.75,1.)),default=160.)
    front=gap(105,0)
    routes=[(dx,dy) for dx,dy in ways if dx>=62 and 25<=abs(dy)<=92
            and lane_gap((dx,dy),rivals)>=29 and gap(dx,dy)>=39]
    if not routes:
        return None
    v=max(routes,key=lambda p:p[0]+.6*min(85.,gap(*p))-.16*abs(p[1]))
    return v if gap(*v)>=front+9 else None


def alongside_marseille(defender, previous, carrier_motion, ways, obstacles):
    """Change direction only if the same defender is matching our run."""
    if carrier_motion is None:
        return None
    x,y=defender
    cx,cy=carrier_motion
    speed=hypot(cx,cy)
    if not 8<=speed<=46 or cx<.62*speed:
        return None
    matches=sorted((hypot(x-u,y-v),u,v) for u,v in previous)
    if not matches or matches[0][0]>25 or (len(matches)>1 and matches[1][0]-matches[0][0]<10):
        return None
    _,u,v=matches[0]
    vx,vy=cx+x-u,cy+y-v
    rival_speed=hypot(vx,vy)
    if not .62*speed<=rival_speed<=1.45*speed or (cx*vx+cy*vy)<.86*speed*rival_speed:
        return None
    # Compare both sides, including where this defender is stepping next.
    projected=(x+max(-8,min(8,vx*.5)),y+max(-8,min(8,vy*.5)))
    hazards=(*obstacles,projected)
    choices=[]
    for side in (-1,1):
        cut=(-26.,side*52.)
        entry=lane_gap(cut,hazards)
        if entry<25 or not any(side*w[1]>=45 for w in ways):
            continue
        shifted=[(u-cut[0],v-cut[1]) for u,v in hazards]
        for w in ways:
            if w[0]<x+19 or side*w[1]<33:
                continue
            gap=lane_gap((w[0]-cut[0],w[1]-cut[1]),shifted)
            if gap>=27 and not cover_closes_route(defender,cut,w,obstacles):
                score=.24*w[0]+1.2*min(63,entry,gap)-.08*abs(w[1])
                choices.append((score,cut,w))
    return max(choices)[1:] if choices else None


def reference_double_touch(close, ball_offset, maximum_gap=47):
    """The close head-on trigger, with an explicit screen-distance limit."""
    if ball_offset is None or hypot(*ball_offset)>18:
        return None
    options=[]
    for x,y in close:
        gap=hypot(x,y)
        ball_gap=hypot(x-ball_offset[0],y-ball_offset[1])
        if 26<=gap<=maximum_gap and 17<=ball_gap<=maximum_gap and x>=.88*gap:
            options.append(((x,y),gap,ball_gap))
    return options[0] if len(options)==1 else None


def early_side_look(timing, ball, normal_gap):
    if timing is None or ball is None or hypot(*ball)>18:
        return None
    if .16<=timing.seconds<=.38 and normal_gap<timing.carrier_gap<=64 and 34<=timing.ball_gap<=63 and timing.defender[0]>=.88*timing.carrier_gap:
        return (timing.defender,timing.carrier_gap,timing.ball_gap)
    return None


def burst_outlet(press, ways, rivals, *, minimum_gap=38):
    """Look beyond the defender's shoulder, not just into any sideways grass."""
    if press is None:
        return None
    px,py=press
    if not 22<=px<=84 or not minimum_gap<=hypot(px,py)<=98:
        return None
    choices=[]
    for x,y in ways:
        if x<px+18 or abs(y)<34 or abs(y)>72 or (abs(py)>15 and y*py>0):
            continue
        gap=lane_gap((x,y),rivals)
        separation=hypot(x-px,y-py)
        if gap<28 or separation<49 or cover_closes_route(press,(0,0),(x,y),rivals):
            continue
        choices.append((x+.3*min(gap,60)-.25*abs(y), (x,y)))
    return max(choices)[1] if choices else None


SPACE_GREEN_GAP=36.

def green_space(gap, has_defenders):
    return has_defenders and gap>=SPACE_GREEN_GAP


def observed_space(right, ways, rivals, ball=None, *, control=False):
    """Show visible geometry even when possession cannot be assigned."""
    sign=1 if right else -1
    def view(v): return (sign*v[0],v[1])
    return (right,tuple(view(v) for v in rivals),
            tuple((view(v),lane_gap(v,rivals)) for v in ways),
            None,view(ball) if ball is not None else None,control)


def watched_press(rivals,close):
    """A visible blocker matters even if the close detector drops that shirt."""
    candidates=nearby_obstacles(rivals,close)
    near=tuple((x,y) for x,y in candidates if hypot(x,y)<=65 and x>=-15)
    return min(near,key=lambda v:hypot(*v),default=None)


def space_pressure_choice(gaps, shadow, rivals, mates, facing, press, can_skill):
    """One on-ball order: skill into visible green, then pass, then clear."""
    if not gaps or not shadow or press is None or hypot(*press)>65:
        return None,None
    green=tuple(v for v,gap in gaps if green_space(gap,True))
    route=double_touch_side(press,tuple(v for v,_ in gaps),rivals) if press[0]>=.88*hypot(*press) else None
    if route is not None and can_skill:
        return Action('solo double touch',route[0],'Skill around the defender into a verified open exit'),route
    if green or route is not None:
        return None,None
    outlet=pressure_outlet(mates,rivals,facing)
    if outlet is not None:
        return outlet,None
    return Action('clear',reason='All dribble and passing lanes blocked under close pressure'),None


def pressure_outlet(mates,rivals,facing):
    passes=tuple(v for v,ok in visible_pass_lanes(mates,rivals,maximum=440) if ok)
    if passes:
        aligned=tuple(v for v in passes if facing is not None
                      and (facing[0]*v[0]+facing[1]*v[1])/hypot(*v)>=.51)
        target=max(aligned or passes,key=lambda v:v[0]-.2*abs(v[1]))
        if aligned:
            return Action('pass',target,'Use the visible passing lane before pressure closes')
        return Action('turn',target,'Face the visible passing lane before pressure closes')
    return None


def early_pressure_choice(timing,gaps,rivals,mates,facing,can_skill,*,pressure_confirmed=False):
    approaching=timing is not None and 52<=timing.carrier_gap<=110 and .26<=timing.seconds<=.58
    if approaching and can_skill and timing.defender[0]>=.88*timing.carrier_gap:
        route=double_touch_side(timing.defender,tuple(v for v,_ in gaps),rivals)
        if route is not None:
            return Action('solo double touch',route[0],'Early skill: closing defender, verified open exit'),route
    if approaching or pressure_confirmed:
        return pressure_outlet(mates,rivals,facing),None
    return None,None


def double_touch_side(press, ways, rivals, *, only_side=None, on_cover_veto=None):
    """Pick the side step first, then an independent gap past the shoulder."""
    if press is None:
        return None
    px,py=press
    obstacles=(*rivals,press)
    options=[]
    rejected_by_cover=False
    for x,y in ways:
        if x<px+24 or not 34<=abs(y)<=80:
            continue
        side=1 if y>0 else -1
        if only_side is not None and side!=only_side:
            continue
        step=(18.,side*49.)
        exit_delta=(x-step[0],y-step[1])
        shifted=tuple((u-step[0],v-step[1]) for u,v in obstacles)
        entry=lane_gap(step,obstacles)
        exit_gap=lane_gap(exit_delta,shifted)
        if min(entry,exit_gap)<26 or hypot(x-px,y-py)<49:
            continue
        if cover_closes_route(press,step,(x,y),rivals):
            rejected_by_cover=True
            continue
        options.append((min(entry,exit_gap),x-.2*abs(y),step,exit_delta))
    if not options and rejected_by_cover and on_cover_veto is not None:
        on_cover_veto()
    return max(options)[2:] if options else None


def after_cut_step(press, ways, rivals, side):
    """Finish moving off the shoulder before steering goalwards."""
    if press is None or side not in (-1,1) or not 32<=hypot(*press)<=93:
        return None
    route=double_touch_side(press,ways,rivals,only_side=side)
    return route[0] if route is not None else None


def cleared_press(old_rival, new_rivals, carrier_motion):
    """Sprint only after matching the original presser behind the carrier."""
    if carrier_motion is None or carrier_motion[0]<9:
        return False
    ox,oy=old_rival
    cx,cy=carrier_motion
    ranked=sorted((hypot(x+cx-ox,y+cy-oy),x) for x,y in new_rivals)
    if not ranked or ranked[0][0]>42:
        return False
    if len(ranked)>1 and ranked[1][0]-ranked[0][0]<11:
        return False
    return ranked[0][1]<=-7


def recut_route(old_rival, rivals, motion, first_side, ways, obstacles):
    """Require a unique opponent following the first move, not a preset second flick."""
    if motion is None or first_side*motion[1]<7 or hypot(*motion)>60:
        return None
    cx,cy=motion
    ox,oy=old_rival
    matches=sorted((hypot(x+cx-ox,y+cy-oy),(x,y)) for x,y in rivals)
    if not matches or not 8<=matches[0][0]<=40:
        return None
    if len(matches)>1 and matches[1][0]-matches[0][0]<10:
        return None
    x,y=matches[0][1]
    if not (24<=hypot(x,y)<=62 and -16<=x<=62 and first_side*(y+cy-oy)>=8):
        return None
    return double_touch_side((x,y),ways,obstacles,only_side=-first_side)


def through_outlet(mates, rivals, old_mates, carrier_delta, dt, facing):
    """Lead a visible, unambiguously advancing teammate into a clear lane."""
    if not .16<=dt<=.42 or facing is None or len(rivals)<2:
        return None
    cx,cy=carrier_delta
    options=[]
    for x,y in mates:
        if not 82<=x<=310 or abs(y)>135:
            continue
        # A conservative onside check: require two visible defenders ahead,
        # rather than assuming the furthest shirt is the last defender.
        if sum(u>=x+12 for u,v in rivals)<2:
            continue
        motion=sorted((hypot(x-u+cx,y-v+cy),x-u+cx,y-v+cy) for u,v in old_mates)
        if not motion or not 11<=motion[0][0]<=48:
            continue
        if len(motion)>1 and motion[1][0]-motion[0][0]<14:
            continue
        _, dx,dy=motion[0]
        if dx<11 or abs(dy)>dx*.75:
            continue
        lead=(x+min(58,dx*.53/dt),y+dy*.28/dt)
        distance=hypot(*lead)
        if (facing[0]*lead[0]+facing[1]*lead[1])/distance<.78:
            continue
        room=min(hypot(lead[0]-u,lead[1]-v) for u,v in rivals)
        if room<43 or lane_gap(lead,rivals)<33:
            continue
        options.append((lead[0]+.20*min(room,90),lead))
    return max(options)[1] if options else None


class CameraCoach:
    def __init__(self, attack_right=True, *, kickoff=False, own_kit="red", rival_kit="pale", reference_gap=47, possession_first=False, solo_carry_first=False, camera_profile="default"):
        self.right=attack_right
        self.own_kit=own_kit
        self.rival_kit=rival_kit
        self.possession_first=possession_first
        self.solo_carry_first=solo_carry_first
        self.camera_profile=camera_profile
        self.mid_own_evidence=None
        self.mid_confirmed=None
        self.mid_pressure_sample=None
        self.reference_gap=reference_gap
        self.history=deque(maxlen=5)
        self.last_feint=-10
        self.side_escape=False
        self.goal_phase=0
        self.goal_at=-10.
        self.goal_missing_since=None
        self.pending_turn=None
        self.last_ball=None
        self.kickoff_pending=kickoff
        self.restart_candidate=None
        self.last_restart=-10.
        self.lock=None
        self.release=None
        self.escape=None
        self.side_chain=None
        self.recut_candidate=None
        self.burst_origin=None
        self.latest_scene_press=None
        self.idle_reason="not started"
        self.press_prediction=None
        self.last_reference_ball=None
        self.restart_receive=None
        self.protected_touch=None
        self.reception_run=None
        self.front_sample=None
        self.cover_veto=None
        self.escape_cut_side=None
        self.escape_adjusted=False
        self.reference_exit_at=None
        self.press_distances=None
        self.last_steer=None
        self.last_space_sprint=-10.
        self.ball_lead=None
        self.cover_hold=None
        self.last_opposing_touch=-10.
        self.press_samples=deque(maxlen=4)
        self.skill_plan=None

    def confirm_dispatch(self, action, at):
        if action.kind=='space sprint':
            self.last_space_sprint=at
        if action.kind in ('solo double touch','solo marseille turn','held feint'):
            self.burst_origin=None
            self.escape_cut_side=1 if action.vector[1]>0 else -1 if action.vector[1]<0 else None
            self.escape_adjusted=False
            if self.latest_scene_press is not None:
                scene,cursor,close=self.latest_scene_press
                front=sorted((hypot(*p),p) for p in close if p[0]>=-5)
                if front and (len(front)==1 or front[1][0]-front[0][0]>=8):
                    self.burst_origin=(scene,cursor,front[0][1])
        if action.kind=='solo double touch' and self.recut_candidate is not None:
            self.side_chain=(at,*self.recut_candidate)
        elif action.kind not in ('steer',):
            self.side_chain=None
        self.recut_candidate=None
        if action.kind=="steer":
            x,y=action.vector
            self.last_steer=(at,(x if self.right else -x,y))
        else:
            self.last_steer=None
        if action.kind in ("pass","through ball","shoot","clear","turn"):
            self.skill_plan=None
        if action.kind in ("pass","through ball","clear") and self.lock is not None:
            self.release=(at,self.lock[1])
        if (action.kind=="pass" and self.restart_candidate is not None
            and action.reason=="Visible center stripe, stationary player, short restart"):
            self.restart_receive=(at,self.restart_candidate[1:])
        if action.kind=="first touch" and self.lock is not None:
            self.protected_touch=(at,self.lock[1])
            self.reception_run=(at,None)
        elif action.kind in ('pass','through ball','shoot','clear','solo double touch','solo marseille turn','held feint'):
            self.reception_run=None

    def hold_for_release(self, at, cursor, touch):
        if self.release is None:
            return False
        start,from_cursor=self.release
        moved=hypot(cursor[0]-from_cursor[0],cursor[1]-from_cursor[1])
        age=at-start
        if age>=1.55 or (age>=.35 and touch is not None and moved>=145):
            self.release=None
            self.history.clear()
            return False
        return True

    def flip(self):
        self.right=not self.right
        self.mid_own_evidence=self.mid_confirmed=self.mid_pressure_sample=None
        self.history.clear()
        self.side_escape=False
        self.pending_turn=None
        self.goal_phase=0
        self.goal_at=-10.
        self.goal_missing_since=None
        self.lock=None
        self.restart_candidate=None
        self.restart_receive=None
        self.protected_touch=None
        self.reception_run=None
        self.front_sample=None
        self.cover_veto=None
        self.escape_cut_side=None
        self.escape_adjusted=False
        self.release=None
        self.escape=None
        self.side_chain=None
        self.recut_candidate=None
        self.burst_origin=None
        self.latest_scene_press=None
        self.last_space_sprint=-10.
        self.last_steer=None
        self.ball_lead=None
        self.cover_hold=None
        self.last_opposing_touch=-10.
        self.press_samples.clear()
        self.skill_plan=None
        self.last_ball=None

    def map_vector(self,action):
        x,y=action.vector
        return Action(action.kind,(x if self.right else -x,y),action.reason)

    def decide(self, raw_frame, at):
        frame=pitch_pixels(raw_frame)
        self.overlay_view=None
        self.overlay_lanes=()
        self.overlay_space=None
        self.idle_reason="no verified safe action"
        self.recut_candidate=None
        self.latest_scene_press=None
        self.press_prediction=None
        self.press_distances=None
        if not open_view(frame):
            self.mid_own_evidence=self.mid_confirmed=self.mid_pressure_sample=None
            self.front_sample=None
            self.side_chain=None
            self.press_samples.clear()
            self.skill_plan=None
            self.cover_hold=None
            self.idle_reason="camera transition, replay, or menu"
            self.history.clear()
            return None
        scene=frame if self.right else np.ascontiguousarray(frame[:,::-1])
        if restart_view(frame):
            self.idle_reason="set piece: waiting for a visible safe outlet"
            self.goal_missing_since=None
            aiming=goal_net_view(frame)
            if aiming and self.goal_phase==0 and at-self.goal_at>1.8:
                self.goal_phase=1
                self.goal_at=at
                return Action('switch_view',reason='Visible behind-goal kick camera')
            if not aiming and self.goal_phase in (0,1) and at-self.goal_at>=.45:
                kicker=goal_keeper_cursor(frame,self.right)
                goal_kick=kicker is not None
                if kicker is None:
                    marked=visible_markers(frame,kit=self.own_kit)
                    if len(marked)==1:
                        kicker=marked[0]
                if kicker is None:
                    return None
                xx,yy=kicker
                calibrated=self.camera_profile=='mid-range'
                ball=(midrange_ball(frame,kicker) if calibrated and goal_kick else None) or visible_ball(frame,kicker)
                if not goal_kick and (ball is None or hypot(ball[0]-xx,ball[1]-yy-78)>200):
                    return None
                cursor=(xx,yy) if self.right else (WIDTH-1-xx,yy)
                mates,rivals,_,_=pitch_players(scene,cursor,own_color=self.own_kit,rival_color=self.rival_kit)
                if ball is not None and hypot(ball[0]-xx,ball[1]-yy-78)<200:
                    bx=(ball[0]-xx)*(1 if self.right else -1)*1024/WIDTH
                    by=(ball[1]-yy)*472/HEIGHT-34
                    mates=tuple((u-bx,v-by) for u,v in mates)
                    rivals=tuple((u-bx,v-by) for u,v in rivals)
                outlet=best_outlet(mates,rivals,None,True,goal_kick=goal_kick)
                self.overlay_view=(kicker,ball,tuple(((u if self.right else -u),v) for u,v in rivals))
                safe_sample=False
                if calibrated and goal_kick and outlet is not None and not rivals and ball is not None:
                    ground=(ball[0] if self.right else WIDTH-1-ball[0],ball[1])
                    safe_sample=restart_corridor_clear(scene,ground,outlet,self.rival_kit)
                guide=visible_pass_lanes(mates,rivals,goal_kick=goal_kick)
                self.overlay_lanes=tuple(((u if self.right else -u,v),ok or (safe_sample and (u,v)==outlet))
                                         for (u,v),ok in guide)
                if outlet is not None and mates and (rivals or safe_sample):
                    self.goal_phase=2
                    reason='Short ground restart to a visible teammate' if goal_kick else 'Short free kick to a visible teammate'
                    return self.map_vector(Action('pass',outlet,reason))
            return None
        if self.goal_phase:
            if self.goal_missing_since is None:
                self.goal_missing_since=at
            elif at-self.goal_missing_since>.9:
                self.goal_phase=0
                self.goal_missing_since=None
        markers=visible_markers(frame,kit=self.own_kit)
        if len(markers)>1:
            self.skill_plan=None
            self.press_samples.clear()
            self.cover_hold=None
            self.idle_reason="multiple possible controlled players"
            self.lock=None
            return None
        inferred=False
        if not markers:
            self.mid_own_evidence=self.mid_confirmed=self.mid_pressure_sample=None
            self.skill_plan=None
            self.idle_reason="controlled player marker not visible"
            if self.cover_hold is not None:
                stamp,prior,vector=self.cover_hold
                if at-stamp<=.30:
                    estimate=reacquire_red(scene,prior,kit=self.own_kit)
                    if estimate is not None and carry_cover(self.cover_hold,at,estimate) is not None:
                        return self.map_vector(Action('cover steer',vector,'Continue goal-side while the same shirt is briefly reacquired'))
                self.cover_hold=None
            if self.lock is None or at-self.lock[0]>.34:
                self.history.clear()
                return None
            candidate=reacquire_red(frame,self.lock[1],kit=self.own_kit)
            if candidate is None:
                return None
            markers=(candidate,)
            inferred=True
        x,y=markers[0]
        cursor=(x,y) if self.right else (WIDTH-1-x,y)
        early_mode=self.camera_profile=='mid-range' and self.solo_carry_first
        mates,rivals,ways,carrier=pitch_players(scene,cursor,own_color=self.own_kit,rival_color=self.rival_kit,
                                               wide_exits=early_mode)
        prev_front=self.front_sample
        if not inferred and self.solo_carry_first:
            front_bodies=reception_opponents(mates,rivals,())
            self.front_sample=(at,cursor,front_bodies)
        aligned=not inferred and central_restart(frame,(x,y))
        if aligned and at-self.last_restart>7:
            if self.restart_candidate is None or hypot(x-self.restart_candidate[1],y-self.restart_candidate[2])>10:
                self.restart_candidate=(at,x,y)
            ready=self.kickoff_pending or at-self.restart_candidate[0]>=.24
            if ready:
                # At the center restart opponents are on the other half.
                # Check nearby player silhouettes, not pale stadium text.
                close_restart=tuple((u*1024/1440,v*1024/1440)
                                    for u,v in local_press(scene,cursor,wide=True,kit=self.rival_kit))
                behind=[p for p in mates if p[0]<-28]
                choices=[p for p in behind if 40<=hypot(*p)<=240 and lane_gap(p,close_restart)>=25]
                minimum_outlets=2 if self.kickoff_pending else 3
                opposing_half=sum(u>20 for u,v in rivals)>=3 and not any(u<-50 for u,v in rivals)
                if (choices and len(behind)>=minimum_outlets
                    and (self.kickoff_pending or opposing_half or len(behind)>=4)
                    and not any(u<-28 and hypot(u,v)<55 for u,v in close_restart)):
                    target=min(choices,key=lambda p:hypot(*p))
                    self.kickoff_pending=False
                    self.last_restart=at
                    return self.map_vector(Action('pass',target,'Visible center stripe, stationary player, short restart'))
        else:
            self.restart_candidate=None
            self.kickoff_pending=False
        touch=read_touch(frame,allow_match=True,cursors=markers)
        self.overlay_view=(None if inferred else (x,y),touch.ball if touch is not None else None,
                           tuple(((dx if self.right else -dx),dy) for dx,dy in rivals))
        weak=touch is None and not inferred and ball_visible_at_feet(frame,cursors=markers)
        just_defended=self.cover_hold is not None and at-self.cover_hold[0]<=.45
        own=ownership_evidence(touch,weak,rivals,self.right,just_defended=just_defended)
        mid=self.camera_profile=='mid-range'
        mid_ball=midrange_ball(frame,(x,y)) if mid and not inferred else None
        mid_state=None
        mid_close=None
        pressure_memory=()
        if mid:
            sx=-1 if not self.right else 1
            mid_state=midrange_possession(mid_ball,(x,y),
                tuple((sx*u,v) for u,v in mates),tuple((sx*u,v) for u,v in rivals))
            if inferred:
                self.mid_own_evidence=self.mid_confirmed=self.mid_pressure_sample=None
            mid_close=tuple((u*1024/1440,v*1024/1440)
                            for u,v in local_press(scene,cursor,kit=self.rival_kit)) if not inferred else ()
            around=nearby_obstacles(rivals,mid_close,radius=230)
            pressure_memory=recent_pressure_blockers(self.mid_pressure_sample,at,cursor,around)
            tracked=tuple(v for v in around if hypot(*v)<=105)
            if tracked:
                self.mid_pressure_sample=(at,cursor,tracked)
            own=midrange_control(self.mid_own_evidence,self.mid_confirmed,at,(x,y),mid_ball,mid_state)
            self.mid_own_evidence=(at,(x,y),mid_ball) if mid_state=='own' else None
            if own:
                self.mid_confirmed=self.mid_own_evidence
            elif mid_state=='rival':
                self.mid_confirmed=None
            touch=Touch((x,y),mid_ball) if own else None
            weak=False
            mark,_,obstacles=self.overlay_view
            self.overlay_view=(mark,mid_ball,obstacles)
            if not own and not inferred:
                around=nearby_obstacles(around,pressure_memory,radius=230)
                seen_ball=((mid_ball[0]-x)*sx*1024/WIDTH,
                           (mid_ball[1]-y-135)*1024/WIDTH) if mid_ball is not None else None
                self.overlay_space=observed_space(self.right,ways,around,seen_ball)
        # Keep the defense context through a pass or selection change, not
        # just while the previous defender's input lease is still active.
        checked_rival=mid
        delta=None
        if mid_state=='rival':
            delta=((mid_ball[0]-x)*(1 if self.right else -1),mid_ball[1]-y-135)
        if not mid and own and at-self.last_opposing_touch<=2.5:
            delta=opponent_ball_delta(scene,cursor,mates,rivals)
            checked_rival=True
            visible=visible_ball(frame,(x,y)) if touch is not None and delta is None else None
            own=regain_evidence(touch,visible,delta)
        if self.hold_for_release(at,(x,y),touch if own and not inferred else None):
            self.mid_own_evidence=self.mid_confirmed=None
            self.idle_reason="pass is releasing or in flight"
            return None
        if inferred and not own:
            self.idle_reason="cannot confirm ball at reacquired player"
            return None
        if own and not inferred:
            self.lock=(at,(x,y))
        if not own:
            self.protected_touch=None
            self.last_reference_ball=None
            self.press_samples.clear()
            self.skill_plan=None
            self.idle_reason="no confirmed ball control or defensive angle"
            self.history.clear()
            self.side_escape=False
            self.pending_turn=None
            self.escape=None
            self.side_chain=None
            self.ball_lead=None
            if not checked_rival:
                delta=opponent_ball_delta(scene,cursor,mates,rivals)
            if delta is None:
                self.last_ball=None
                cover=carry_cover(self.cover_hold,at,cursor)
                if cover is not None:
                    recent_press=at-self.last_opposing_touch<=.24 and touch is None and not weak
                    if recent_press:
                        return self.map_vector(Action('cover press',cover,'Keep Press through one brief missed ball frame'))
                    return self.map_vector(Action('cover steer',cover,'Keep same defender goal-side across one missed ball frame'))
                self.cover_hold=None
                return None
            old=self.last_ball
            self.last_ball=(at,delta,cursor)
            if (old is None or at-old[0]>.42 or hypot(delta[0]-old[1][0],delta[1]-old[1][1])>58
                or hypot(cursor[0]-old[2][0],cursor[1]-old[2][1])>90):
                return None
            # One ambiguous ball frame should not start the strict regain
            # timer during a reception still supported by the next clear touch.
            self.last_opposing_touch=at
            self.reception_run=None
            home_y=None
            if abs(delta[1])<155 and cursor[0]<1780:
                own_spot=find_spot(np.ascontiguousarray(scene[:,::-1]),
                                   ((WIDTH-1-cursor[0])*1024/WIDTH,(cursor[1]+90)*472/HEIGHT))
                if own_spot is not None and own_spot[0]>=34:
                    home_y=own_spot[1]*HEIGHT/472
            cover=pressure_vector(delta,old[1],at-old[0],home_axis_y=home_y)
            if cover is None:
                self.cover_hold=None
                return None
            self.cover_hold=(at,cursor,cover)
            return self.map_vector(Action('cover press',cover,'Hold Press on the confirmed opposing carrier while covering goal-side'))
        self.last_ball=None
        self.cover_hold=None
        close=mid_close if mid else tuple((u*1024/1440,v*1024/1440)
                                          for u,v in local_press(scene,cursor,kit=self.rival_kit))
        if pressure_memory:
            # Stale coordinates can veto a move, never create a skill, pass or clearance.
            self.idle_reason='Hold input until the nearby defender is reacquired'
            shadow=nearby_obstacles(rivals,(*close,*pressure_memory),radius=230)
            ball_pos=((touch.ball[0]-x)*sx*1024/WIDTH,(touch.ball[1]-y-135)*1024/WIDTH) if touch else None
            self.overlay_space=observed_space(self.right,ways,shadow,ball_pos)
            return None
        mark,ball,wide=self.overlay_view
        sign=1 if self.right else -1
        self.overlay_view=(mark,ball,nearby_obstacles(wide,tuple((sign*u,v) for u,v in close)))
        if touch is not None and not inferred:
            bx=(touch.ball[0]-x)*sign*1024/WIDTH
            by=(touch.ball[1]-y)*472/HEIGHT-34
            seen_mates=tuple((u-bx,v-by) for u,v in mates)
            seen_rivals=tuple((u-bx,v-by) for u,v in nearby_obstacles(rivals,close,radius=500 if early_mode else 330))
            self.overlay_lanes=tuple(((sign*u,v),ok) for (u,v),ok in
                visible_pass_lanes(seen_mates,seen_rivals,maximum=440 if early_mode else 365))
        timing=None
        timing_rivals=nearby_obstacles(rivals,close,radius=135) if early_mode else close
        if touch is not None and not inferred:
            offset=((touch.ball[0]-x)*(1 if self.right else -1)*1024/WIDTH,
                    (touch.ball[1]-y-(135 if mid else 90))*1024/WIDTH)
            for stamp,prior,old_close,old_offset in reversed(self.press_samples):
                if hypot(cursor[0]-prior[0],cursor[1]-prior[1])<=85:
                    timing=time_to_pressure(old_close,timing_rivals,old_offset,offset,at-stamp)
                    if timing is not None:
                        break
            self.last_reference_ball=(at,cursor,offset)
            self.press_samples.append((at,cursor,timing_rivals,offset))
        elif inferred:
            self.press_samples.clear()
        self.press_prediction=timing
        facing=None; threat=None; runner_history=None
        for earlier,old_scene,old_cursor,previous,old_mates in self.history:
            dt=at-earlier
            if not .15<=dt<=.42 or hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])>80:
                continue
            delta=pitch_motion(old_scene,scene,Touch(old_cursor,old_cursor),Touch(cursor,cursor))
            if delta is not None and 7<=hypot(*delta)<=85:
                m=hypot(*delta)
                facing=(delta[0]/m,delta[1]/m)
                threat=(continuous_press(previous,close,dt)
                        or marked_head_on(previous,close,facing))
                runner_history=(old_mates,(delta[0]*1024/WIDTH,delta[1]*472/HEIGHT),dt)
                route_previous=previous
                break
        straight=None; straight_threat=None
        if touch is not None and not inferred:
            lead=((touch.ball[0]-x)*(1 if self.right else -1),touch.ball[1]-y)
            if self.ball_lead is not None and self.last_steer is not None and at-self.last_steer[0]<=.32:
                prev,prev_cursor,old_lead,old_close=self.ball_lead
                straight=horizontal_feint_cue(old_lead,lead,self.last_steer[1],
                           same_player=hypot(x-prev_cursor[0],y-prev_cursor[1])<65,dt=at-prev)
                if straight is not None:
                    straight_threat=(continuous_press(old_close,close,at-prev)
                                     or marked_head_on(old_close,close,straight))
            self.ball_lead=(at,(x,y),lead,close)
        else:
            self.ball_lead=None
        self.history.append((at,scene,cursor,close,mates))
        ball_for_reference=None
        source=None
        if touch is not None and not inferred:
            ball_for_reference=offset
            source='fresh'
        elif weak and self.last_reference_ball is not None:
            previous_at, old_cursor, old_ball=self.last_reference_ball
            if at-previous_at<=.20 and hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])<=48:
                ball_for_reference=old_ball
                source='brief continuation'
        head_on=[(u,v) for u,v in close if u>=.88*hypot(u,v)]
        if head_on:
            u,v=min(head_on,key=lambda pair:hypot(*pair))
            self.press_distances=dict(carrier_px=round(hypot(u,v),1), source=source)
            if ball_for_reference is not None:
                bx,by=ball_for_reference
                self.press_distances.update(ball_px=round(hypot(u-bx,v-by),1),
                                            touch_px=round(hypot(bx,by),1))
        near=min((hypot(*p) for p in close),default=1000.)
        if source=="fresh" and not inferred:
            self.latest_scene_press=(scene,cursor,close)
        local_rivals=nearby_obstacles(rivals,close)
        shadow=tuple((u,v) for u,v in local_rivals if hypot(u,v)<=230)
        gaps=tuple((v,lane_gap(v,shadow)) for v in ways)
        skill_preview=None
        head=sorted((hypot(*v),v) for v in shadow if v[0]>=.65*hypot(*v))
        if source=='fresh' and not inferred and head and 28<=head[0][0]<=88:
            skill_preview=double_touch_side(head[0][1],ways,shadow)
        def view_heading(v):
            return (v[0] if self.right else -v[0],v[1])
        self.overlay_space=(self.right,tuple(view_heading(v) for v in shadow),
                            tuple((view_heading(v),gap) for v,gap in gaps),
                            tuple(view_heading(v) for v in (skill_preview[0],tuple(a+b for a,b in zip(*skill_preview))))
                            if skill_preview else None,
                            view_heading(ball_for_reference) if source=='fresh' else None)
        contested=near<=92
        if not self.solo_carry_first:
            spot=find_spot(scene,carrier)
            if spot is not None and hypot(*spot)<=44:
                return Action('shoot',reason='Visible penalty-area shooting position')
        if not self.solo_carry_first and not contested and runner_history is not None and not inferred:
            target=through_outlet(mates,rivals,*runner_history,facing)
            if target is not None:
                # Verify the intended landing area is visible grass.
                xx=round(carrier[0]+target[0]); yy=round(carrier[1]+target[1])
                sx=round(xx*WIDTH/1024); sy=round(yy*HEIGHT/472)
                if 15<sx<WIDTH-15 and 180<sy<FIELD_BOTTOM-15:
                    r,g,b=scene[sy-9:sy+10,sx-9:sx+10].astype(np.int16).transpose(2,0,1)
                    if ((g>r+12)&(g>b+16)).mean()>.7:
                        return self.map_vector(Action('through ball',target,'Visible onside runner and clear grass behind'))
        if self.restart_receive is not None:
            sent,kicker=self.restart_receive
            if at-sent>3.35:
                self.restart_receive=None
            elif source=='fresh' and .55<=at-sent and hypot(x-kicker[0],y-kicker[1])>=145:
                self.restart_receive=None
                shirts=tuple((u*1024/1440,v*1024/1440) for u,v in
                    local_press(scene,cursor,wide=True,kit=self.rival_kit,track_gold=True))
                opponents=reception_opponents(mates,rivals,(*close,*shirts))
                step=reception_route(ways,mates,opponents)
                if step is not None:
                    self.skill_plan=None
                    self.escape=None
                    self.side_chain=None
                    return self.map_vector(Action('first touch',step,'First restart touch away from the closing defender'))
                # A quiet reception needs no extra touch input, but the
                # receiver can still use the follow-up if a defender closes.
                if self.solo_carry_first:
                    self.reception_run=(at,None)
        if self.protected_touch is not None:
            sent,receiver=self.protected_touch
            age=at-sent
            if age>=.82 or hypot(x-receiver[0],y-receiver[1])>150:
                self.protected_touch=None
            elif source=='fresh' and not inferred and age>=.20 and facing is not None and not self.solo_carry_first:
                shirts=tuple((u*1024/1440,v*1024/1440) for u,v in
                    local_press(scene,cursor,wide=True,kit=self.rival_kit,track_gold=True))
                opponents=reception_opponents(mates,rivals,(*close,*shirts))
                outlet=best_outlet(mates,opponents,facing,True)
                if outlet is not None:
                    self.protected_touch=None
                    return self.map_vector(Action('pass',outlet,'Release the aligned outlet after the protected first touch'))
            if self.protected_touch is not None and age<.47:
                self.idle_reason="Let the recipient finish the protected first touch"
                return None

        if self.possession_first and source=='fresh' and near<=94 and not inferred:
            outlet=best_outlet(mates,nearby_obstacles(rivals,close,radius=500),facing,True)
            if outlet is not None and facing is not None:
                self.side_chain=None
                self.escape=None
                self.skill_plan=None
                return self.map_vector(Action('pass',outlet,'Keep possession: release the safe outlet before contact'))
        if self.side_chain is not None:
            sent,old_scene,old_cursor,old_rival,first_side=self.side_chain
            age=at-sent
            if age>.78 or hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])>105:
                self.side_chain=None
            elif age>=.25 and source=='fresh' and not inferred:
                drift=pitch_line_motion(old_scene,scene,old_cursor,cursor)
                route=recut_route(old_rival,close,drift,first_side,ways,local_rivals)
                if route is not None:
                    step,exit_lane=route
                    self.side_chain=None
                    self.escape=(at+.24,exit_lane)
                    self.reference_exit_at=at+.24
                    self.last_feint=at
                    return self.map_vector(Action('solo double touch',step,
                        'Same defender followed the first cut; reverse into the open goal-side lane'))
        if self.escape is not None:
            start,exit_lane=self.escape
            if at<start:
                self.idle_reason="Let the skill touch finish before judging the exit"
                return None
            blocked=lane_gap(exit_lane,local_rivals)<26
            if at-start>=.50 or blocked:
                if (blocked and at-start<.50 and self.solo_carry_first and source=='fresh'
                    and not inferred and not self.escape_adjusted):
                    front=[p for p in close if p[0]>=.86*hypot(*p)]
                    if len(front)==1:
                        step=after_cut_step(front[0],ways,local_rivals,self.escape_cut_side)
                        if step is not None:
                            self.escape_adjusted=True
                            return self.map_vector(Action('steer',step,'Finish the side step before turning goalwards'))
                self.escape=None
                self.reference_exit_at=None
            elif near>=35 and not inferred:
                if self.reference_exit_at==start and source=='fresh' and near>=32 and self.burst_origin is not None:
                    old_scene,old_cursor,old_rival=self.burst_origin
                    drift=pitch_line_motion(old_scene,scene,old_cursor,cursor)
                    if cleared_press(old_rival,local_rivals,drift):
                        self.escape=None
                        self.reference_exit_at=None
                        self.burst_origin=None
                        return self.map_vector(Action('solo sprint',exit_lane,'Ball retained and the tracked presser is behind us'))
                return self.map_vector(Action('steer',exit_lane,'Continue into the open exit while checking ball control'))
        # A covering shirt can disappear behind the carrier for a few frames.
        # Keep the veto briefly on that same carrier; allow safe passes as usual.
        def remember_cover():
            self.cover_veto=(at,cursor)
        def active_cover_veto():
            if self.cover_veto is not None:
                when,where=self.cover_veto
                if at-when<.78 and hypot(cursor[0]-where[0],cursor[1]-where[1])<82:
                    return True
                self.cover_veto=None
            return False
        seen_press=watched_press(rivals,close) if early_mode else None
        def skill_window():
            late=early_mode and (seen_press is not None and hypot(*seen_press)<36
                                or timing is not None and timing.seconds<.18)
            return not late and not active_cover_veto() and at-self.last_feint>1.2

        blocker=min((v for v in timing_rivals if 64<=v[0]<=120 and abs(v[1])<=44),
                    key=lambda v:hypot(*v),default=None) if early_mode else None
        pressed_early=blocker is not None and not any(v[0]>=blocker[0]+18 and gap>=43 for v,gap in gaps)
        early_window=early_mode and timing is not None and 52<=timing.carrier_gap<=110 and .26<=timing.seconds<=.58
        if (seen_press is not None or early_window or pressed_early) and source=='fresh' and not inferred and hypot(*ball_for_reference)<=18:
            wide=tuple((u*1024/1440,v*1024/1440) for u,v in
                       local_press(scene,cursor,wide=True,kit=self.rival_kit,track_gold=True))
            opponents=nearby_obstacles(rivals,(*close,*wide),radius=500)
            action,route=early_pressure_choice(timing,gaps,opponents,mates,facing,skill_window(),
                                               pressure_confirmed=pressed_early)
            if action is None and seen_press is not None:
                action,route=space_pressure_choice(gaps,shadow,opponents,mates,facing,seen_press,skill_window())
            if action is not None:
                self.skill_plan=None
                if route is not None:
                    step,exit_delta=route
                    self.escape=(at+.24,exit_delta)
                    self.reference_exit_at=at+.24
                    self.last_feint=at
                    endpoint=tuple(a+b for a,b in zip(step,exit_delta))
                    self.overlay_space=(*self.overlay_space[:3],(view_heading(step),view_heading(endpoint)),self.overlay_space[4])
                else:
                    self.overlay_space=(*self.overlay_space[:3],None,self.overlay_space[4])
                    self.overlay_lanes=tuple((view_heading(v),ok) for v,ok in visible_pass_lanes(mates,opponents,maximum=440))
                    if action.kind=='turn':
                        if self.pending_turn is not None and at-self.pending_turn<.65:
                            self.idle_reason='Finish turning toward the open passing lane'
                            return None
                        self.pending_turn=at
                    else:
                        self.pending_turn=None
                return self.map_vector(action)
        if (self.solo_carry_first and prev_front is not None and source=='fresh'
            and not inferred and skill_window() and self.escape is None):
            prev_at,prev_cursor,previous_bodies=prev_front
            if hypot(cursor[0]-prev_cursor[0],cursor[1]-prev_cursor[1])<=106:
                defender=advancing_pressure(close,front_bodies,previous_bodies,ball_for_reference,at-prev_at)
                if defender is not None:
                    obstacles=reception_skill_obstacles((*front_bodies,*close),close,previous_bodies)
                    catching=shoulder_cover(obstacles,previous_bodies,at-prev_at)
                    route=double_touch_side(defender,ways,(*obstacles,*catching),on_cover_veto=remember_cover)
                    if route is not None:
                        step,exit_lane=route
                        self.last_feint=at
                        self.skill_plan=None
                        self.escape=(at+.24,exit_lane)
                        self.reference_exit_at=at+.24
                        self.recut_candidate=(scene,cursor,defender,1 if step[1]>0 else -1)
                        return self.map_vector(Action('solo double touch',step,
                            f'Early cut against a tracked closing defender at {hypot(*defender):.0f}px'))

        if self.solo_carry_first and self.reception_run is not None:
            sent, previous=self.reception_run
            age=at-sent
            if age>3.25 or (previous is not None and hypot(cursor[0]-previous[1][0],cursor[1]-previous[1][1])>113):
                self.reception_run=None
            elif source=='fresh' and not inferred and age>=.30:
                opponents=reception_opponents(mates,rivals,close)
                self.reception_run=(sent,(at,cursor,opponents))
                if skill_window() and previous is not None:
                    old_at,old_cursor,earlier=previous
                    defender=reception_press(close,earlier,ball_for_reference,at-old_at)
                    tracked_body=defender is None and not close
                    if tracked_body:
                        defender=reception_body_press(close,opponents,earlier,ball_for_reference,at-old_at)
                    if defender is not None:
                        obstacles=reception_skill_obstacles(opponents,close,earlier)
                        if tracked_body:
                            # Repeated components of the same shirt must not
                            # become a second defender. Do not merge a real
                            # covering opponent that has its own lateral lane.
                            def same_fragment(u,v):
                                du,dv=u-defender[0],v-defender[1]
                                return (18<=du<=46 and abs(dv)<=30
                                        and any(12<=x-u<=33 and abs(y-v)<=12 for x,y in earlier))
                            obstacles=tuple((u,v) for u,v in obstacles if not same_fragment(u,v))
                        route=double_touch_side(defender,ways,obstacles,on_cover_veto=remember_cover)
                        if route is not None:
                            step,exit_lane=route
                            self.recut_candidate=(scene,cursor,defender,1 if step[1]>0 else -1)
                            self.escape=(at+.24,exit_lane)
                            self.reference_exit_at=at+.24
                            self.last_feint=at
                            self.skill_plan=None
                            return self.map_vector(Action('solo double touch',step,
                                f'After protected first touch: cut past the approaching defender at {hypot(*defender):.0f}px'))

        # A close head-on approach can trigger without a separate facing estimate.
        if not inferred and skill_window():
            # Marseille needs an earlier trigger for the cut-back, with
            # current-frame possession, not an inferred or carried-over touch.
            track_close=close
            track_gold=self.rival_kit=='yellow' and source=='fresh'
            if track_gold:
                track_close=tuple((u*1024/1440,v*1024/1440)
                    for u,v in local_press(scene,cursor,kit='yellow',track_gold=True))
            early=reference_double_touch(track_close,ball_for_reference,60) if source=='fresh' else None
            if early is not None:
                defender,gap,ball_gap=early
                wider_ball=visible_ball(frame,(x,y))
                if wider_ball is not None and hypot(wider_ball[0]-touch.ball[0],wider_ball[1]-touch.ball[1])>22:
                    early=None
            if early is not None:
                for earlier,old_scene,old_cursor,old_close,old_mates in reversed(self.history):
                    if not .13<=at-earlier<=.34 or hypot(cursor[0]-old_cursor[0],cursor[1]-old_cursor[1])>82:
                        continue
                    drift=pitch_line_motion(old_scene,scene,old_cursor,cursor)
                    if drift is None:
                        continue
                    if track_gold:
                        old_close=tuple((u*1024/1440,v*1024/1440)
                            for u,v in local_press(old_scene,old_cursor,kit='yellow',track_gold=True))
                    turn=alongside_marseille(defender,old_close,drift,ways,nearby_obstacles(local_rivals,track_close))
                    if turn is not None:
                        cut,exit_lane=turn
                        self.last_feint=at
                        self.skill_plan=None
                        self.escape=(at+.28,exit_lane)
                        self.reference_exit_at=at+.28
                        self.press_distances=dict(carrier_px=round(gap,1),ball_px=round(ball_gap,1),
                            touch_px=round(hypot(*ball_for_reference),1),source='fresh tracked',
                            opponent_offset=(round(defender[0],1),round(defender[1],1)))
                        return self.map_vector(Action('solo marseille turn',cut,
                            f'Defender running alongside at {gap:.0f}px; change direction toward the open exit'))
            early_side=early_side_look(timing,ball_for_reference,self.reference_gap) if source=="fresh" and len(self.press_samples)>=3 else None
            reference=early_side or reference_double_touch(close,ball_for_reference,self.reference_gap)
            if reference is not None and (timing is None or timing.phase != 'late'):
                defender,gap,ball_gap=reference
                route=double_touch_side(defender,ways,(*local_rivals,*close),on_cover_veto=remember_cover)
                if route is not None:
                    step,exit_lane=route
                    if source=='fresh':
                        self.recut_candidate=(scene,cursor,defender,1 if step[1]>0 else -1)
                    self.last_feint=at
                    self.skill_plan=None
                    self.escape=(at+.24,exit_lane)
                    self.reference_exit_at=at+.24
                    return self.map_vector(Action('solo double touch',step,
                        f'{"Earlier tracked side gap" if early_side else "Side gap then goal-side exit"}: carrier {gap:.0f}px, ball {ball_gap:.0f}px'))
        pass_rivals=local_rivals
        if contested and len(mates)>1:
            # The pressing player isn't necessarily the only interception risk.
            # Add wide, shorts-validated shirt cues only to passing decisions.
            wide_press=tuple((u*1024/1440,v*1024/1440) for u,v in
                local_press(scene,cursor,wide=True,kit=self.rival_kit,track_gold=True))
            pass_rivals=nearby_obstacles(rivals,(*close,*wide_press),radius=500)
        outlet=best_outlet(mates,pass_rivals,facing,contested)
        previous_plan=self.skill_plan
        self.skill_plan=None
        if timing is not None and skill_window():
            stride=facing or straight
            visible_rivals=(*local_rivals,*close)
            exit_lane=burst_outlet(timing.defender,ways,visible_rivals)
            if stride is not None and exit_lane is not None:
                move=tutorial_feint((stride[0]*20,stride[1]*20),timing.defender,ways,close)
                if move is not None and move.kind=='solo double touch':
                    route=double_touch_side(timing.defender,ways,visible_rivals,on_cover_veto=remember_cover)
                    if route is None:
                        move=None
                    else:
                        step,exit_lane=route
                        move=Action(move.kind,step)
                if (move is not None and move.kind=='solo marseille turn'
                    and cover_closes_route(timing.defender,move.vector,exit_lane,visible_rivals)):
                    move=None
                if move is not None and (facing is not None or move.kind=='solo double touch'):
                    self.skill_plan, fire=plan_skill(at,timing,move.kind,previous_plan)
                    if fire:
                        self.skill_plan=None
                        self.escape=(at+.24,exit_lane)
                        self.reference_exit_at=at+.24
                        self.last_feint=at
                        return self.map_vector(Action(move.kind,move.vector,
                            f'Tracked press: gap {timing.ball_gap:.0f}px; contact in {timing.seconds:.2f}s'))
        if (self.solo_carry_first and source=='fresh' and not inferred
                and runner_history is not None and self.skill_plan is None
                and 58<=near<=122 and not active_cover_veto()):
            _,motion,age=runner_history
            target=matchup_escape(ways,local_rivals,route_previous,motion,age)
            if target is not None:
                return self.map_vector(Action('steer',target,
                    'Carry diagonally away from the matching defender'))

        if ((near<=64 and self.skill_plan is None or timing is not None and timing.phase=='late')
                and facing is not None and outlet is not None and not inferred):
            self.pending_turn=None
            self.side_escape=False
            self.escape=None
            self.skill_plan=None
            return self.map_vector(Action('pass',outlet,'Release the aligned outlet before the tackle'))
        if timing is None and previous_plan is None and facing is None and straight_threat is not None and skill_window():
            route=double_touch_side(straight_threat,ways,(*local_rivals,*close),on_cover_veto=remember_cover)
            if route is not None:
                move=tutorial_feint((20,0),straight_threat,ways,close)
                if move is not None and move.kind=='solo double touch':
                    step,exit_lane=route
                    self.escape=(at+.24,exit_lane)
                    self.reference_exit_at=at+.24
                    self.last_feint=at
                    return self.map_vector(Action(move.kind,step,'Side gap and a visible exit past a square defender'))
        if timing is None and previous_plan is None and facing is not None and skill_window() and not inferred:
            rivals_for_exit=(*local_rivals,*close)
            exit_lane=burst_outlet(threat,ways,rivals_for_exit)
            move=tutorial_feint((facing[0]*20,facing[1]*20),threat,ways,close)
            route=double_touch_side(threat,ways,rivals_for_exit) if move is not None and move.kind=='solo double touch' else None
            if route is not None:
                step,exit_lane=route
                self.escape=(at+.24,exit_lane)
                self.reference_exit_at=at+.24
                self.last_feint=at
                return self.map_vector(Action(move.kind,step,'Side gap and a visible goal-side exit'))
            if (move is not None and move.kind=='solo marseille turn' and exit_lane is not None
                and not cover_closes_route(threat,move.vector,exit_lane,rivals_for_exit)):
                self.last_feint=at
                self.escape=(at+.28,exit_lane)
                self.reference_exit_at=at+.28
                return self.map_vector(Action(move.kind,move.vector,'Closing defender at an angle; open side'))
            if near>=45 and exit_lane is not None:
                self.escape=(at+.24,exit_lane)
                self.reference_exit_at=at+.24
                self.last_feint=at
                return self.map_vector(Action('held feint',exit_lane,'Sharp Touch attempt diagonally past the closing defender'))
        hold_for_skill=(self.skill_plan is not None and near>=55 and
            any(v[0]>=max(25,.6*abs(v[1])) and lane_gap(v,local_rivals)>=28 for v in ways))
        if seen_press is not None:
            green=tuple(v for v,gap in gaps if green_space(gap,bool(shadow))
                        and lane_gap(v,(seen_press,))>=40)
            if green and source=='fresh' and not inferred:
                return self.map_vector(Action('steer',max(green,key=lambda v:v[0]-.25*abs(v[1])),
                                              'Steer away from the visible defender into an open lane'))
            self.idle_reason='Visible defender blocks the carry; no verified safe release'
            return None
        if self.solo_carry_first and source=='fresh' and near>64 and not active_cover_veto():
            if mid and self.skill_plan is None:
                target=midrange_diagonal(ways,local_rivals)
                if target is not None:
                    return self.map_vector(Action('steer',target,'Mid Range: change lanes before the defender closes'))
            if not inferred and timing is None and at-self.last_space_sprint>=.72:
                target=open_sprint_lane(ways,local_rivals,ball_for_reference,facing)
                if target is not None:
                    return self.map_vector(Action('space sprint',target,'Short sprint into clear grass'))
            forward=[v for v in ways if v[0]>=62 and lane_gap(v,local_rivals)>=34]
            if forward:
                target=max(forward,key=lambda v:v[0]+.45*min(85,lane_gap(v,local_rivals))-.12*abs(v[1]))
                return self.map_vector(Action('steer',target,'Solo carry while a clear goal-side lane remains'))
        if not self.solo_carry_first and outlet is not None and facing is not None and not hold_for_skill and (not self.possession_first or not inferred):
            self.skill_plan=None
            self.pending_turn=None
            self.side_escape=False
            return self.map_vector(Action('pass',outlet,'Visible teammate; clear lane and aligned stride'))
        if not self.solo_carry_first and contested and facing is None and outlet is not None and near>=49:
            if self.pending_turn is None or at-self.pending_turn>1.3:
                self.pending_turn=at
                return self.map_vector(Action('turn',outlet,'Turn toward a visible short outlet before contact'))
        safe=[v for v in ways if lane_gap(v,local_rivals)>=28]
        cover_veto=active_cover_veto()
        forward=[v for v in safe if v[0]>=max(25,.6*abs(v[1]))]
        if forward and not cover_veto:
            self.side_escape=False
            return self.map_vector(Action('steer',max(forward,key=lambda v:v[0]-.17*abs(v[1])),
                                          'Carry forward through visible grass'))
        self.idle_reason=("no aligned pass or forward escape under pressure" if contested
                          else "no safe visible forward lane")
        if cover_veto:
            safe=[v for v in safe if v[0]<=22]
            self.idle_reason='Covering defender can reach the skill exit; checking for a safe outlet'
        if contested and not self.side_escape and safe:
            self.side_escape=True
            return self.map_vector(Action('steer',max(safe,key=lambda v:lane_gap(v,local_rivals)),
                                          'One pitch-confirmed escape touch'))
        return None
