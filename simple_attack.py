"""One pitch-camera-only attack for Spain (red) vs Argentina (pale)."""
from dataclasses import dataclass
from math import hypot
from os import getenv
import cv2
import numpy as np
from tactics import components


@dataclass(frozen=True)
class Attack:
    kind: str
    vector: tuple[float,float] | None = None


def length(p):
    return hypot(*p)


def between(a,b):
    return hypot(a[0]-b[0],a[1]-b[1])


def lane_gap(target, opponents):
    dx,dy=target
    q=dx*dx+dy*dy
    if q<1:
        return 0.
    return min((hypot(x-dx*min(1.,max(.08,(x*dx+y*dy)/q)),
                      y-dy*min(1.,max(.08,(x*dx+y*dy)/q)))
                for x,y in opponents),default=1000.)


def late_press(previous, now, dt):
    """Unique nearby opponent closing; relative pace gives time to contact."""
    if not .07<=dt<=.27:
        return None
    threats=[]
    for p in now:
        distance=length(p)
        if not 33<=distance<=103 or p[0]<-26:
            continue
        old=sorted((between(p,q),q) for q in previous)
        if not old or old[0][0]>56 or (len(old)>1 and old[1][0]-old[0][0]<12):
            continue
        q=old[0][1]
        if any(between(q,other)-old[0][0]<10 for other in now if other!=p):
            continue
        speed=(length(q)-distance)/dt
        if speed<43:
            continue
        contact=(distance-25)/speed
        if .10<=contact<=.49:
            threats.append((contact,p))
    threats.sort()
    if not threats or (len(threats)>1 and threats[1][0]-threats[0][0]<.10):
        return None
    return threats[0][1]


def choose(*, ball, mates, rivals, exits, previous=(), dt=0., spot=None, can_feint=True):
    if not ball:
        return Attack('hold')
    if spot is not None and length(spot)<=44:
        return Attack('shoot')
    press=late_press(previous,rivals,dt)
    if press is not None and can_feint:
        # Aim away from the presser into real grass, retaining forward momentum.
        safe=[]
        for v in exits:
            if v[0]<-10 or abs(v[1])<34:
                continue
            if lane_gap(v,rivals)<31:
                continue
            p=-(press[0]*v[0]+press[1]*v[1])/(length(press)*length(v))
            if p>=-.39 and (abs(press[1])<14 or press[1]*v[1]<0):
                safe.append((p+.003*v[0],v))
        if safe:
            return Attack('feint',max(safe)[1])
    candidates=[]
    # A clear receiving lane is not usable if the kick is already under a tackle.
    kick_room = min(map(length,rivals),default=1000.) >= 43
    for m in (mates if kick_room else ()):
        x,y=m
        if x<64 or not 75<=length(m)<=650:
            continue
        receive=min((between(m,p) for p in rivals),default=1000.)
        if receive>=46 and lane_gap(m,rivals)>=34:
            # Highest upfield, then furthest from pressure. Never recycle backwards.
            candidates.append((x,receive,m))
    if candidates:
        return Attack('pass',max(candidates)[2])

    # If no pass, keep moving short distances into open grass. If the spot is
    # visible, the closer safe exit to the spot wins, not the touchline.
    target=spot if spot is not None else (230,-15)
    safe=[v for v in exits if lane_gap(v,rivals)>=31]
    if safe:
        return Attack('carry',min(safe,key=lambda v: between(v,target)))
    return Attack('hold')


def pitch_players(frame,cursor,*,own_color=None,rival_color=None,wide_exits=False):
    """Return local relative projections. Masks exclude HUD and paint-only blobs."""
    w,h=1024,472
    pic=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA).astype(np.int16)
    x=cursor[0]*w/frame.shape[1];y=cursor[1]*h/frame.shape[0]+34
    top,bottom,left,right=68,367,25,1001
    crop=pic[top:bottom,left:right]
    r,g,b=crop.transpose(2,0,1)
    grass=(g>r+10)&(g>b+16)
    red=(r>94)&(r>g*1.48)&(r>b*1.21)
    pale=(r>120)&(g>128)&(b>143)&(g-r<57)&(b-g>=-12)&(b-g<51)
    dark=(b>g+4)&(b>r+4)&(r<113)&(g<119)
    white=(r>145)&(g>145)&(b>139)&(abs(r-g)<28)&(abs(g-b)<38)
    blue=(b>96)&(b>r+32)&(b>g+18)&(g>36)
    yellow=(r>145)&(g>118)&(b<100)&(r+18>=g)
    navy=(b>=r+3)&(b>=g-12)&(b<135)&(r<96)&(g<108)
    black=(r<81)&(g<81)&(b<88)&(abs(r-g)<18)
    colors={'red':red,'pale':pale,'white':white,'blue':blue,
            'yellow':yellow,'navy':navy,'black':black}
    own_color=own_color or getenv('EFOOTBALL_CAMERA_OWN','red')
    rival_color=rival_color or getenv('EFOOTBALL_CAMERA_RIVAL','pale')
    if own_color not in colors or rival_color not in colors or own_color==rival_color:
        return (),(),(),(x,y)
    def points(mask,shirt):
        out=[]
        for (_,_,bw,bh,area),(cx,cy) in components(mask.astype(np.uint8)):
            cx,cy=round(cx),round(cy)
            if not(3<=bw<=28 and 4<=bh<=35 and 12<=area<=410 and .24<=bw/bh<=2.3):
                continue
            close=dark[cy+2:cy+21,max(0,cx-7):cx+8].sum()
            lower=white[cy+2:cy+19,max(0,cx-7):cx+8].sum()
            supported=(~grass)[cy+2:cy+19,max(0,cx-5):cx+6].sum()
            if close+lower<3 and (shirt not in ('navy','blue') or supported<16):
                continue
            border=grass[max(0,cy-3):cy+12,max(0,cx-12):cx+13]
            if border.size==0 or border.mean()<.21:
                continue
            if shirt=='blue':
                # Digital blue boards looked like up to 38 teammates. They
                # have grass below, but not locally above and on both sides.
                above=grass[max(0,cy-13):max(0,cy-4),max(0,cx-12):cx+13]
                lside=grass[max(0,cy-5):cy+9,max(0,cx-13):max(0,cx-5)]
                rside=grass[max(0,cy-5):cy+9,cx+6:cx+14]
                if any(not strip.size or strip.mean()<.32 for strip in (above,lside,rside)):
                    continue
            px,py=left+cx+3-x,top+cy+9-y
            if length((px,py))<24 or any(between((px,py),q)<(19 if shirt=="blue" else 15) for q in out):
                continue
            out.append((float(px),float(py)))
        return tuple(out)
    def visible(v):
        for q in (.25,.5,.75,1.0):
            px,py=round(x+v[0]*q)-left,round(y+v[1]*q)-top
            if not(7<=px<right-left-7 and 7<=py<bottom-top-7):
                return False
            if grass[py-6:py+7,px-6:px+7].mean()<.46:
                return False
        return True
    moves=((110,0),(100,38),(100,-38),(80,65),(80,-65),(40,62),(40,-62),
           (34,0),(22,31),(22,-31),(-8,50),(-8,-50))
    if wide_exits:
        moves+=((135,-78),(135,78),(105,-90),(105,90),(22,-88),(22,88))
    rivals=points(colors[rival_color],rival_color)
    if rival_color=='navy':
        # Very dark kits can lose their blue tint beside a carrier. Limit
        # neutral-dark silhouettes to that local region and require a tall body.
        neutral=(r<100)&(g<109)&(b<122)&(g<=r+17)&(g<=b+13)
        body=cv2.morphologyEx(neutral.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        close=[]
        for (_,_,bw,bh,area),(cx,cy) in components(body):
            px,py=left+cx+3-x,top+cy+9-y
            if (4<=bw<=16 and 12<=bh<=28 and 32<=area<=190
                    and .22<=bw/bh<=.85 and 19<=length((px,py))<=78
                    and top+cy>=115 and not any(between((px,py),q)<17 for q in (*rivals,*close))):
                close.append((float(px),float(py)))
        rivals=(*rivals,*close)
    return points(colors[own_color],own_color),rivals,tuple(v for v in moves if visible(v)),(x,y)


def penalty_spot(front_top,front_bottom,goal_top,goal_bottom):
    """Project the 11m spot from the four corners of the 16.5m penalty box."""
    box=np.float32([front_top,front_bottom,goal_top,goal_bottom])
    # From front of box to goal line, the spot lies 5.5m into the box.
    plane=np.float32([[0,0],[0,1],[1,0],[1,1]])
    matrix=cv2.getPerspectiveTransform(plane,box)
    point=cv2.perspectiveTransform(np.float32([[[1./3,.5]]]),matrix)[0,0]
    return tuple(float(i) for i in point)


def find_spot(frame, carrier):
    """Only estimate the penalty spot when the right box outline is visible."""
    im=cv2.resize(frame,(1024,472),interpolation=cv2.INTER_AREA)
    crop=im[60:350,470:1000].astype(np.int16)
    r,g,b=crop.transpose(2,0,1)
    white=((r>153)&(g>155)&(b>130)&(abs(r-g)<37)&(abs(g-b)<54)).astype(np.uint8)*255
    lines=cv2.HoughLinesP(white,1,np.pi/180,39,minLineLength=56,maxLineGap=13)
    if lines is None:
        return None
    hs=[]; ss=[]
    for x1,y1,x2,y2 in lines.reshape(-1,4):
        if y2<y1:
            x1,x2,y1,y2=x2,x1,y2,y1
        x1,x2,y1,y2=x1+470,x2+470,y1+60,y2+60
        dy,dx=y2-y1,x2-x1
        if abs(dx)>=67 and dy<=9:
            hs.append((min(x1,x2),max(x1,x2),(y1+y2)/2))
        if dy>=63 and .40<=dx/dy<=1.85:
            ss.append((x1,y1,x2,y2,dx/dy))
    for upper in sorted(hs,key=lambda p:p[2]):
        for lower in sorted(hs,key=lambda p:p[2],reverse=True):
            y0,y1=upper[2],lower[2]
            if not 77<=y1-y0<=257:
                continue
            def edge_x(z,s): return z[0]+(s-z[1])*z[4]
            left=[z for z in ss if abs(edge_x(z,y0)-upper[0])<=18
                  and abs(edge_x(z,y1)-lower[0])<=18
                  and z[1]<=y0+26 and z[3]>=y1-31 and z[4]<.91]
            if not left:
                continue
            front=max(left,key=lambda z:z[3]-z[1])
            right=[z for z in ss if edge_x(z,y0)-edge_x(front,y0)>105
                   and abs(edge_x(z,y0)-upper[1])<=35
                   and abs(edge_x(z,y1)-lower[1])<=39]
            if not right:
                continue
            goal=max(right,key=lambda z:z[3]-z[1])
            px,py=penalty_spot((edge_x(front,y0),y0),(edge_x(front,y1),y1),
                               (edge_x(goal,y0),y0),(edge_x(goal,y1),y1))
            if 515<px<1000 and 70<py<340:
                return px-carrier[0], py-carrier[1]
    return None
