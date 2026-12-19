"""Read-only live visualization. Encoding runs off the controller thread."""
from pathlib import Path
from queue import Queue,Full
from threading import Thread
import cv2
import time
import os
import base64,json
from collections import deque
import numpy as np
from pitch_only import green_space

WIDTH=2340
HEIGHT=855
GRAY=(220,229,240)
GREEN=(100,233,158)
GOLD=(40,211,255)
BLUE=(248,199,87)

def paint(frame, mark, ball, rivals, vector, caption, *, view_width=900,touch=None,lanes=()):
    full_height=frame.shape[0]
    height=round(view_width*full_height/WIDTH)
    img=cv2.cvtColor(cv2.resize(frame,(view_width,height)),cv2.COLOR_RGB2BGR)
    def pt(x,y):
        return round(x*view_width/WIDTH),round(y*height/full_height)
    if mark:
        x,y=mark
        feet=pt(x,y+90)
        cv2.ellipse(img,feet,(11,7),0,0,360,GRAY,2,cv2.LINE_AA)
        opposite=[]
        for dx,dy in rivals:
            if (dx*dx+dy*dy)**.5>205:continue
            q=pt(x+dx*WIDTH/1024,y+90+dy*WIDTH/1024)
            if 0<q[0]<view_width and 20<q[1]<height:
                opposite.append((dx*dx+dy*dy,q))
                cv2.circle(img,q,7,GOLD,2,cv2.LINE_AA)
        if opposite:
            _,q=min(opposite)
            cv2.line(img,feet,q,GOLD,1,cv2.LINE_AA)
        if vector and any(vector):
            dx,dy=vector
            stop=pt(x+dx*WIDTH/1024,y+90+dy*WIDTH/1024)
            cv2.arrowedLine(img,feet,stop,BLUE,3,cv2.LINE_AA,tipLength=.22)
    if ball:
        origin=pt(*ball)
        for (dx,dy),clear in lanes:
            goal=pt(ball[0]+dx*WIDTH/1024,ball[1]+dy*full_height/472)
            color=(102,255,145) if clear else (54,164,255)
            if 0<=goal[0]<view_width and 0<=goal[1]<height:
                cv2.line(img,origin,goal,color,2 if clear else 1,cv2.LINE_AA)
                cv2.circle(img,goal,7,color,2,cv2.LINE_AA)
        cv2.circle(img,origin,6,GREEN,2,cv2.LINE_AA)
    if touch:
        args,offset,latency=touch
        kind,*data=args
        pink=(218,123,255)
        def point(x,y): return pt(x-offset,y)
        def ring(x,y): cv2.circle(img,point(x,y),11,pink,2,cv2.LINE_AA)
        def stroke(x,y,u,v):
            ring(x,y)
            if (x,y)!=(u,v):
                cv2.arrowedLine(img,point(x,y),point(u,v),pink,2,cv2.LINE_AA,tipLength=.22)
                cv2.circle(img,point(u,v),5,pink,-1,cv2.LINE_AA)
        if kind in ('steer','steer_press') and len(data)==2:
            stroke(470,690,*data)
            if kind=='steer_press':ring(1852,750)
        elif len(data)>=6:
            if kind in ('feint','sharp_touch','feint_bend'):ring(1760,762)
            stroke(*data[:4])
        cv2.putText(img,f'TOUCH COMMAND: {kind}   |   helper returned in {latency:.0f} ms',
                    (15,height-13),cv2.FONT_HERSHEY_SIMPLEX,.52,pink,2,cv2.LINE_AA)
    overlay=np.full((height+66,view_width,3),(33,24,16),np.uint8)
    overlay[:height]=img
    cv2.putText(overlay,caption[:102],(15,height+23),cv2.FONT_HERSHEY_SIMPLEX,.58,GRAY,1,cv2.LINE_AA)
    cv2.putText(overlay,'White: carrier | Green line: clear | Amber: blocked / unverified | Blue: move',(15,height+49),cv2.FONT_HERSHEY_SIMPLEX,.49,GRAY,1,cv2.LINE_AA)
    return overlay

def paint_space(width,space):
    height=245
    panel=np.full((height,width,3),(21,35,29),np.uint8)
    def label(s,x,y,scale=.49,color=GRAY,weight=1):
        cv2.putText(panel,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,weight,cv2.LINE_AA)
    label('DRIBBLE SPACE | MAIN CAMERA',16,25,.67,GREEN,2)
    if space is None:
        label('No confirmed carrier or open-play geometry in this frame.',17,62)
        return panel
    right,rivals,ways,skill=space[:4]
    ball=space[4] if len(space)>4 else None
    control=space[5] if len(space)>5 else True
    car=(width//2,132)
    def p(v):
        return (int(np.clip(car[0]+1.64*v[0],11,width-11)),
                int(np.clip(car[1]+.74*v[1],44,height-35)))
    for g in (30,60,90):
        cv2.ellipse(panel,car,(round(1.64*g),round(.74*g)),0,0,360,(61,77,67),1,cv2.LINE_AA)
    for v,gap in sorted(ways,key=lambda q:q[1]):
        blocked=bool(rivals) and not green_space(gap,True)
        col=(54,132,220) if blocked else (94,174,105) if control and rivals else (152,156,166)
        cv2.line(panel,car,p(v),col,1,cv2.LINE_AA)
        cv2.circle(panel,p(v),5,col,2,cv2.LINE_AA)
    for v in rivals:
        cv2.circle(panel,p(v),9,GOLD,2,cv2.LINE_AA)
    if rivals:
        near=min(rivals,key=lambda v:v[0]*v[0]+v[1]*v[1])
        cv2.line(panel,car,p(near),GOLD,1,cv2.LINE_AA)
        nx,ny=p(near)
        distance=(near[0]**2+near[1]**2)**.5
        label(f'You to nearest opponent: {distance:.1f} tracking px',17,57,.49,GOLD)
        label(f'{distance:.0f}',min(width-75,nx+13),max(54,ny-9),.47,GOLD)
        if ball is not None:
            rival=min(rivals,key=lambda v:(v[0]-ball[0])**2+(v[1]-ball[1])**2)
            ball_gap=((rival[0]-ball[0])**2+(rival[1]-ball[1])**2)**.5
            label(f'Ball to nearest opponent: {ball_gap:.1f} tracking px',17,77,.49,GOLD)
            cv2.circle(panel,p(ball),4,GREEN,-1,cv2.LINE_AA)
        else:
            label('Ball to opponent: ball not confirmed',17,77,.49,GRAY)
    else:
        label('No defenders detected here; green clearance withheld.',17,61)
    if not control:
        label('Possession unconfirmed',width-225,61,.52,GOLD,2)
    if skill:
        side,exit=skill
        cv2.arrowedLine(panel,car,p(side),BLUE,3,cv2.LINE_AA,tipLength=.24)
        cv2.arrowedLine(panel,p(side),p(exit),GREEN,3,cv2.LINE_AA,tipLength=.23)
        label('Skill exit candidate',width-213,59,.48,BLUE,2)
    cv2.circle(panel,car,11,(241,243,242),-1,cv2.LINE_AA)
    cv2.circle(panel,car,12,(32,90,230),3,cv2.LINE_AA)
    label('Goal: '+('RIGHT' if right else 'LEFT'),width-138,25,.53,GRAY,2)
    label('White: you | Gold: defenders | Green: open | Amber: blocked | Gray: unverified | Blue: skill entry',16,height-15,.46)
    return panel


class FrameAudit:
    """One bounded sequence of evaluated frames, rendered off the input thread."""
    def __init__(self,out):
        self.out=Path(out)
        self.before=deque(maxlen=8)
        self.sequence=None
        self.end=None
        self.done=False
        self.long=os.environ.get("EFOOTBALL_LONG_AUDIT")=="1"
        self.limit=150 if self.long else 29

    def add(self,stamp,jpg,action,touch):
        if self.done:return
        row=(stamp,bytes(jpg),action.kind if action else 'wait',touch)
        moving=any(q[2]=='steer' for q in list(self.before)[-4:])
        trigger=action and (action.kind in ('solo double touch','solo marseille turn')
                            or (action.kind=='space sprint' and moving)
                            or action.reason.startswith('Mid Range:'))
        if self.long: trigger=True
        if self.sequence is None and trigger:
            self.sequence=list(self.before)
            self.end=stamp+(36 if self.long else 1.8)
        if self.sequence is not None:
            self.sequence.append(row)
            if stamp>=self.end or len(self.sequence)>=self.limit:
                self.save()
        else:
            self.before.append(row)

    def save(self):
        if not self.sequence or self.done:return
        rows=self.sequence[:self.limit]
        data=[dict(t=round(1000*(t-rows[0][0])),action=action,touch=touch,
                   frame=base64.b64encode(jpg).decode('ascii')) for t,jpg,action,touch in rows]
        html="<!doctype html><html><meta charset=\"utf-8\"><title>Watford frame audit</title><style>body{font:16px system-ui;background:#121d29;color:#edf8f2;margin:18px}main{max-width:960px;margin:auto}img{width:100%;display:block}button,input{font:inherit;margin:6px}input{width:55%}strong{color:#a5e6be}</style><main><h1>Watford: frame by frame</h1><p>Recorded pitch, bot detections and space map. Pink paths show acknowledged touch commands.</p><img id=\"view\" alt=\"Annotated pitch and space map\"><div><button id=\"prev\">Previous</button><input id=\"slider\" type=\"range\" min=\"0\" value=\"0\"><button id=\"next\">Next</button></div><p><strong id=\"label\"></strong></p><small>Sampled controller frames, not every phone refresh. Use left and right arrows.</small></main><script>const rows=__DATA__;let k=0;const view=document.querySelector('#view'),slider=document.querySelector('#slider'),label=document.querySelector('#label');slider.max=rows.length-1;function draw(i){k=Math.max(0,Math.min(rows.length-1,i));const r=rows[k];slider.value=k;view.src='data:image/jpeg;base64,'+r.frame;label.textContent='Frame '+(k+1)+'/'+rows.length+' | +'+r.t+' ms | Bot: '+r.action+(r.touch?' | Touch: '+r.touch[0][0]+' ('+Math.round(r.touch[2])+' ms helper)':'');}slider.oninput=()=>draw(Number(slider.value));document.querySelector('#prev').onclick=()=>draw(k-1);document.querySelector('#next').onclick=()=>draw(k+1);document.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();draw(k+(e.key==='ArrowRight'?1:-1));}};draw(0);</script></html>"
        self.out.write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf-8')
        self.done=True


class OverlayFeed:
    def __init__(self,path,audit=None):
        self.audit=FrameAudit(audit) if audit else None
        self.path=Path(path)
        self.queue=Queue(1)
        self.last=-10.
        self.recent_touch=None
        Thread(target=self._run,daemon=True).start()

    def note_touch(self,args,offset,start,end):
        if args and args[0]!='ping':
            self.recent_touch=(end,(args,offset,1000*(end-start)))

    def offer(self,frame,stamp,observation,action,reason,*,observe=False,lanes=(),space=None):
        if stamp-self.last<(.28 if self.audit and self.audit.long and not self.audit.done else
                            .085 if self.audit and not self.audit.done else .18):return
        self.last=stamp
        recent=self.recent_touch
        touch=recent[1] if recent and time.monotonic()-recent[0]<.50 and not observe else None
        try:self.queue.put_nowait((frame,observation,action,reason,observe,touch,lanes,space,stamp))
        except Full:pass

    def _run(self):
        tmp=self.path.with_suffix('.tmp')
        while True:
            frame,obs,action,reason,observe,touch,lanes,space,stamp=self.queue.get()
            mark,ball,rivals=obs if obs is not None else (None,None,())
            caption=(('SUGGESTED: ' if observe else '')+action.kind.upper()+' | '+action.reason) if action else 'NO INPUT | '+reason
            result=paint(frame,mark,ball,rivals,action.vector if action else None,caption,touch=touch,lanes=lanes)
            result=np.vstack((result,paint_space(result.shape[1],space)))
            ok,data=cv2.imencode('.jpg',result,[cv2.IMWRITE_JPEG_QUALITY,73])
            if not ok:continue
            try:
                if self.audit and not self.audit.done:
                    self.audit.add(stamp,data,action,touch)
                tmp.write_bytes(data.tobytes())
                tmp.replace(self.path)
            except OSError:pass
