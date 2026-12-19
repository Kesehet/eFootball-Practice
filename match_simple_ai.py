"""Use the simple camera-first attack against AI; leave team defense intact."""
import os
from math import hypot
from time import monotonic

import numpy as np

import match
import phone
from pitch_view import Touch, local_press, pitch_motion, read_touch
from simple_attack import Attack, choose, find_spot, lane_gap, late_press, pitch_players
from tactics import PITCH_H, PITCH_W, Play, ball_visible_at_feet, match_scoreboard_visible, selection_cursors, lane_clearance, nearest

old_read=phone.read_radar
camera_frame=None
frame_time=-10
history=None
press_history=None
tutorial_history=[]
lateral_origin=None
last_scene=None
last_feint=-10
last_read=-10
cached_spot=None
spot_count=0
spot_time=-10


def read(frame):
    global camera_frame,frame_time,lateral_origin
    if frame is not camera_frame:
        camera_frame=frame
        frame_time=monotonic()
    state=old_read(frame)
    if state.phase=='opponent':
        lateral_origin=None
        tutorial_history.clear()
    return state


def visible_markers(frame, *, kit="red"):
    selected=[]
    for x,y in selection_cursors(frame):
        if not 216<=y<=747 or not 45<=x<frame.shape[1]-45:
            continue
        patch=frame[y+23:y+94,x-22:x+23].astype(np.int16)
        r,g,b=patch.transpose(2,0,1)
        red=(r>100)&(r>g+34)&(r>b+24)
        grass=(g>r+10)&(g>b+16)
        shirt=red if kit=="red" else (b>95)&(b>r+32)&(b>g+23)
        if shirt.sum()>=26 and grass.mean()>=.29:
            selected.append((x,y))
    return tuple(selected)


def continuous_press(previous, current, dt):
    """Track one approaching shirt across a brief missed detection."""
    if not .16<=dt<=.42:
        return None
    def merge(points):
        kept=[]
        for x,y in sorted(points,key=lambda p:hypot(*p)):
            if not any(hypot(x-u,y-v)<15 for u,v in kept):
                kept.append((x,y))
        return kept
    prev,now=merge(previous),merge(current)
    choices=[]
    for x,y in now:
        d=hypot(x,y)
        if x<13 or not 27<=d<=95:
            continue
        spans=sorted((hypot(u-x,v-y),u,v) for u,v in prev)
        if not spans or spans[0][0]>43 or (len(spans)>1 and spans[1][0]-spans[0][0]<13):
            continue
        _,u,v=spans[0]
        if any(hypot(u-a,v-b)<spans[0][0]-3 for a,b in now if (a,b)!=(x,y)):
            continue
        if hypot(u,v)-d>=max(8,25*dt):
            choices.append((d,(x,y)))
    choices.sort()
    return choices[0][1] if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>=15) else None


def tutorial_feint(facing, press, ways, rivals):
    """Directions are relative to the carrier's verified on-pitch stride."""
    if facing is None or press is None:
        return None
    speed,range_to_press=hypot(*facing),hypot(*press)
    if not (7 <= speed <= 85 and range_to_press>1):
        return None
    ux,uy=(facing[0]/speed,facing[1]/speed)
    if ux<.43:  # no sideways stall or reverse-facing named trick
        return None
    ahead=(ux*press[0]+uy*press[1])/range_to_press
    if ahead>=.85:
        return Attack('solo double touch',(ux*60,uy*60))
    if ahead<.15:
        return None
    options=[]
    for vx,vy in ((-uy,ux),(uy,-ux)):
        lane=(vx*55,vy*55)
        if (vx*press[0]+vy*press[1])>0 or lane_gap(lane,rivals)<26:
            continue
        if not any(way[0]>=34 and (way[0]*vx+way[1]*vy)>=17
                   and lane_gap(way,rivals)>=31 for way in ways):
            continue
        options.append((lane_gap(lane,rivals),lane))
    return Attack('solo marseille turn',max(options)[1]) if options else None


def visible_plan(right):
    global history,press_history,last_scene,last_read,spot_count,cached_spot,spot_time
    sign=1 if right else -1
    frame=camera_frame
    if frame is None or monotonic()-frame_time>.22:
        return Attack('hold')
    if frame_time-last_read<.105 and last_scene is not None and last_scene[0]==sign:
        return last_scene[1]
    last_read=frame_time
    markers=visible_markers(frame)
    if len(markers)!=1 or (not ball_visible_at_feet(frame,cursors=markers) and read_touch(frame,allow_match=True,cursors=markers) is None):
        # An unreadable frame invalidates earlier steering. Recheck the
        # next frame rather than returning the previous move from cache.
        last_scene=None
        press_history=None
        return Attack('hold')
    native_cursor=markers[0]
    cursor=native_cursor
    scene=frame if right else np.ascontiguousarray(frame[:,::-1])
    if not right:
        cursor=(scene.shape[1]-1-cursor[0],cursor[1])
    mates,rivals,ways,carrier=pitch_players(scene,cursor)
    previous,dt=(),0.
    if history is not None and history[0]==sign:
        previous=history[2]
        dt=frame_time-history[1]
        # The same opponent cannot be associated across a changed ball-carrier
        # track or a stale view.
        if abs(carrier[0]-history[3][0])>72 or abs(carrier[1]-history[3][1])>65:
            previous,dt=(),0.
    history=(sign,frame_time,rivals,carrier)
    if frame_time-spot_time>=.22 or (last_scene and last_scene[0]!=sign):
        spot=find_spot(scene,carrier)
        if spot and cached_spot and abs(spot[0]-cached_spot[0])+abs(spot[1]-cached_spot[1])<48:
            spot_count+=1
        else:
            spot_count=int(spot is not None)
        cached_spot=spot
        spot_time=frame_time
    use_spot=cached_spot if spot_count>=2 else None
    tutorial=os.environ.get('EFOOTBALL_TUTORIAL_FEINT')=='1'
    toward=tutorial or os.environ.get('EFOOTBALL_FEINT_TOWARD_PRESS')=='1'
    if toward:
        close=tuple((x*1024/1440,y*1024/1440) for x,y in local_press(scene,cursor))
        presser=None
        stride=None
        if press_history and press_history[0]==sign:
            _,at,last,point,*prev=press_history
            if hypot(cursor[0]-point[0],cursor[1]-point[1])<=58:
                presser=late_press(last,close,frame_time-at)
                if tutorial and presser and len(prev)==2 and frame_time-last_feint>1.20:
                    before,old_native=prev
                    move=pitch_motion(before,frame,Touch(old_native,old_native),
                                      Touch(native_cursor,native_cursor))
                    if move is not None:
                        stride=(sign*move[0],move[1])
        press_history=(sign,frame_time,close,cursor,frame,native_cursor)
        if tutorial:
            tutorial_history[:]=[row for row in tutorial_history if row[0]==sign and frame_time-row[1]<=.42]
            if frame_time-last_feint>1.20 and (presser is None or stride is None or hypot(*stride)<7):
                for _,at,prior,before,old_native in tutorial_history:
                    elapsed=frame_time-at
                    if hypot(native_cursor[0]-old_native[0],native_cursor[1]-old_native[1])>72:
                        continue
                    contender=continuous_press(prior,close,elapsed)
                    if contender is None:
                        continue
                    move=pitch_motion(before,frame,Touch(old_native,old_native),
                                      Touch(native_cursor,native_cursor))
                    if move is not None and 7<=hypot(*move)<=85:
                        presser,stride=contender,(sign*move[0],move[1])
                        break
            if close:
                tutorial_history.append((sign,frame_time,close,frame,native_cursor))
        if presser is not None and frame_time-last_feint>1.20 and not (
                use_spot is not None and hypot(*use_spot)<=44):
            plan=(tutorial_feint(stride,presser,ways,close) if tutorial
                  else Attack('feint',presser))
            if plan is not None:
                last_scene=(sign,plan)
                return plan
    far_targets=mates if len(rivals)>=3 and len(previous)>=3 else ()
    plan=choose(ball=True,mates=far_targets,rivals=rivals,exits=ways,
                previous=previous,dt=dt,spot=use_spot,can_feint=not toward and frame_time-last_feint>1.20)
    last_scene=(sign,plan)
    return plan


def pressure_reset(radar, frame, right, recent=(), *, allow_turn=False):
    # This is a plain outlet, not a give-and-go. Check both the visible
    # teammate direction and the tracked positions before flicking.
    origin, heading = radar.carrier, radar.heading
    if origin is None or len(radar.opponents)<5:
        return None
    pressure=nearest(origin,radar.opponents)
    if not 9 <= pressure <= (31 if allow_turn else 25):
        return None
    markers=visible_markers(frame)
    if len(markers)!=1 or not (ball_visible_at_feet(frame,cursors=markers)
            or read_touch(frame,allow_match=True,cursors=markers)):
        return None
    x,y=markers[0]
    scene=frame if right else np.ascontiguousarray(frame[:,::-1])
    cursor=(x,y) if right else (scene.shape[1]-1-x,y)
    mates,_,_,_=pitch_players(scene,cursor)
    sign=1 if right else -1
    sight=[(sign*u,1.18*v) for u,v in mates if 32<=hypot(u,v)<=245]
    ox,oy=origin
    options=[]
    turns=[]
    for tx,ty in radar.teammates:
        dx,dy=tx-ox,ty-oy
        length=hypot(dx,dy)
        if not 12<=length<=32 or abs(ty-PITCH_H/2)<16 and (tx if right else PITCH_W-tx)<15:
            continue
        aligned=heading is not None and (heading[0]*dx+heading[1]*dy)/max(
                 1e-6,hypot(*heading)*length)>=.58
        if not aligned and not (allow_turn and pressure>=16):
            continue
        if any(hypot(tx-u,ty-v)<6 for u,v in recent):
            continue
        if not any((u*dx+v*dy)/(length*hypot(u,v))>=.94
                   and .09 <= length/hypot(u,v) <= .34 for u,v in sight):
            continue
        gap=lane_clearance(origin,(tx,ty),radar.opponents)
        space=nearest((tx,ty),radar.opponents)
        if gap>=9 and space>=13:
            score=min(gap,24)+min(space,28)-.22*length
            (options if aligned else turns).append((score,(tx,ty)))
    if not options:
        if not turns:
            return None
        target=max(turns)[1]
        return Play('turn',target,'Open body toward a verified short outlet before contact')
    target=max(options)[1]
    return Play('pass',target,'Short visible outlet under pressure; do not run into the tackle',receiver=target)


def sideways_escape(dx,dy):
    return dx < max(2.0,.62*abs(dy))


def lateral_available(origin, right):
    return lateral_origin is None or (origin[0]-lateral_origin)*(1 if right else -1)>=6


def choose_ai(radar,right=True,recent=(),**kw):
    # Existing match loop handles team defense, kickoffs and set pieces.
    if kw.get('forecast_forward_only') or radar.carrier is None:
        return None
    act=visible_plan(right)
    ox,oy=radar.carrier
    sign=1 if right else -1
    if act.kind=='shoot':
        return Play('shoot',(PITCH_W if right else 0,PITCH_H/2),
                    'Camera locates the penalty spot under the controlled player')
    if (act.kind in ('carry','hold') and camera_frame is not None
            and monotonic()-frame_time<=.15 and os.environ.get('EFOOTBALL_PRESSURE_RESET')=='1'):
        reset=pressure_reset(radar,camera_frame,right,recent,
                    allow_turn=os.environ.get('EFOOTBALL_PREPARE_RESET')=='1' and kw.get('allow_turn',True))
        if reset is not None:
            return reset
    if act.vector is None:
        return None
    x,y=act.vector
    scale=.19 if act.kind=='pass' else .14
    dx,dy=sign*x*scale,y*scale*1.18
    if act.kind=='carry':
        # Reuse the short joystick gesture and its motion-based replan.
        # Cap the step without changing the camera's chosen direction.
        shrink=max(1,hypot(dx,dy)/10)
        dx,dy=dx/shrink,dy/shrink
    dest=(min(PITCH_W,max(0,ox+dx)),min(PITCH_H,max(0,oy+dy)))
    if abs(dest[0]-ox)+abs(dest[1]-oy)<2:
        return None
    lateral=(act.kind=='carry' and os.environ.get('EFOOTBALL_PROGRESSIVE_CARRY')=='1'
             and sideways_escape(sign*dx,dy))
    if lateral and not lateral_available((ox,oy),right):
        return None
    reasons={'solo double touch':'Right tap, then left flick along the camera-confirmed stride',
             'solo marseille turn':'Right tap, then left flick at a right angle into a checked exit',
             'pass':'Highest clear teammate visible on the pitch camera',
             'feint':('Tap right and swipe left pad toward the closing defender'
                      if os.environ.get('EFOOTBALL_FEINT_TOWARD_PRESS')=='1' else
                      'Late escape opposite the pressing defender into visible space'),
             'carry':'One sideways escape' if lateral else 'Carry toward the spot through empty pitch'}
    kind=act.kind
    continuous=os.environ.get('EFOOTBALL_CONTINUOUS_STEER')=='1'
    if kind=='carry':
        kind='steer' if continuous else 'solo carry'
    elif kind=='feint' and continuous and os.environ.get('EFOOTBALL_HELD_FEINT')=='1':
        return Play('held feint',dest,'Hold the right touch while steering left pad')
    return Play(kind,dest,reasons[act.kind],receiver=dest if act.kind=='pass' else None)


def bridge_camera_steer(previous, frame, origin, right):
    """Steer only along a newly checked camera lane for the same carrier."""
    if not match_scoreboard_visible(frame):
        return None
    before, current = visible_markers(previous), visible_markers(frame)
    if len(before)!=1 or len(current)!=1:
        return None
    x,y=current[0]
    if hypot(x-before[0][0],y-before[0][1])>48:
        return None
    # Require the actual in-play HUD and a fresh, visible ball. A cursor
    # on its own can stay lit when a rival starts winning the tackle.
    tile = frame[64:72,2085:2100].mean()
    bars = frame[57:70,[2137,2148]].mean()
    if tile<135 or bars>tile-30:
        return None
    if not (ball_visible_at_feet(frame,cursors=current)
            or read_touch(frame,allow_match=True,cursors=current)):
        return None
    scene=frame if right else np.ascontiguousarray(frame[:,::-1])
    cursor=(x,y) if right else (scene.shape[1]-1-x,y)
    _,rivals,exits,_=pitch_players(scene,cursor)
    move=choose(ball=True,mates=(),rivals=rivals,exits=exits,can_feint=False)
    if move.kind!='carry' or move.vector is None:
        return None
    dx,dy=move.vector
    # Brief camera-only bridging must not restart the sideways escape budget.
    if os.environ.get('EFOOTBALL_PROGRESSIVE_CARRY')=='1' and sideways_escape(dx,dy*1.18):
        return None
    dx=dx if right else -dx
    dy*=1.18
    scale=10/max(10,hypot(dx,dy))
    ox,oy=origin
    target=(min(PITCH_W,max(0,ox+dx*scale)),min(PITCH_H,max(0,oy+dy*scale)))
    if hypot(target[0]-ox,target[1]-oy)<2:
        return None
    return Play('steer',target,'Pitch camera confirms current ball control during minimap dropout')


old_gesture=phone.Phone.gesture
def gesture(self,play,origin,**kwargs):
    global last_feint,lateral_origin
    if play.kind in ('feint','held feint','solo double touch','solo marseille turn'):
        last_feint=monotonic()
    result=old_gesture(self,play,origin,**kwargs)
    if play.kind in ('steer','solo carry') and play.reason=='One sideways escape':
        lateral_origin=origin[0]
    return result


if __name__=='__main__':
    phone.read_radar=read
    phone.choose_space_play=choose_ai
    phone.camera_steer_bridge=bridge_camera_steer
    phone.Phone.gesture=gesture
    match.main()
