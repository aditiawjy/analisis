"""Approximate ground plane for the EA FC broadcast view, in metres."""
from collections import deque
from dataclasses import dataclass, replace
import threading

import cv2
import numpy as np


AREAS = ("Dalam kotak kita", "Dekat kotak kita", "Pertahanan kita",
         "Tengah lapangan", "Pertahanan lawan", "Dekat kotak lawan",
         "Dalam kotak lawan")


def spot_name(u,v):
    """Allow for projection error; proximity alone never excludes a ball."""
    if abs(v-34)<=1.5:
        if min(abs(u-11),abs(u-94))<=1.2:
            return "Titik penalti"
        if abs(u-52.5)<=1.2:
            return "Titik tengah"
    return ""


def territory(x, y, direction):
    """Fixed team perspective; never depend on the last player to touch the ball."""
    if direction not in (-1,1) or not (0<=x<=105 and 0<=y<=68):
        return {}
    depth = x if direction==1 else 105-x
    end = min(depth,105-depth)
    lateral = abs(y-34)
    # Distance to the rectangle, not just the goal line: corners are wide.
    gap = np.hypot(max(0,end-16.5),max(0,lateral-20.16))
    if gap==0:
        area = 1
    elif gap<=10:
        area = 2
    elif end<35:
        area = 3
    else:
        area = 4
    if depth>52.5:
        area = 8-area
    return dict(area_kita=area,lokasi_bola=AREAS[area-1],progres_kita_pct=round(depth/1.05,1),
                jarak_gawang_kita_m=round(float(np.hypot(depth,lateral)),1),
                jarak_gawang_lawan_m=round(float(np.hypot(105-depth,lateral)),1))


# Broadcast camera, measured on centre circles and penalty boxes of five
# matches in two games: pixels per metre grow by GROW per image row, and a
# metre across the pitch shrinks with the camera angle (HEIGHT). BASE is the
# zoom of an unknown match; PitchMapper learns the real one.
GROW,HEIGHT,ROW,BASE = .057,45.,.052,7.3
BOX = 40.32
LEAN = -.55         # a box front leans this much when the camera follows a corner kick


def along(view,old,new):
    """Metres between two image points measured along the touchline, positive to the right."""
    a,b = (view.ground(*old),view.ground(*new)) if view is not None else (None,None)
    if a and b:
        return b[0]-a[0]
    return (new[0]-old[0])/(BASE+ROW*new[1])


def box_height(scale,far=True):
    """Image rows covered by the penalty box, from the scale at one corner."""
    left = HEIGHT-BOX*GROW*scale if far else HEIGHT+BOX*GROW*scale
    return BOX*scale**2/left if left>4 else 600.


def corner_scale(height):
    """Scale at the far corner of a box whose two corners are painted."""
    b = GROW*height
    return float((np.sqrt(b*b+4*HEIGHT*height/BOX)-b)/2)


@dataclass
class Projection:
    x: float
    y: float
    slope: float
    scale: float
    field_x: float
    field_y: float

    def ground(self, x, y):
        # Horizontal scale grows towards the near touchline. This is a
        # constrained homography, not a division of the image into thirds.
        dy = y-self.y
        ppm = self.scale+GROW*dy
        if ppm < 5:
            return None
        u = self.field_x+(x-self.x-self.slope*dy)/ppm
        v = self.field_y+HEIGHT*dy/(self.scale*ppm)
        return (u,v) if 0<=u<=105 and 0<=v<=68 else None

    def column(self, u, y):
        return self.x+self.slope*(y-self.y)+(u-self.field_x)*(self.scale+GROW*(y-self.y))

    def row(self, v):
        """Image row of a line parallel to the touchline."""
        dv = v-self.field_y
        return self.y+dv*self.scale**2/max(1.,HEIGHT-dv*self.scale*GROW)


_lines = threading.local()


def line_segments(gray):
    """Straight edges of a picture. Slow, and several steps ask for the same frame."""
    last = getattr(_lines,"last",None)
    if last is None or not np.array_equal(last[0],gray):
        last = _lines.last = gray.copy(),find_lines(gray)
    return last[1]


def find_lines(gray):
    found = cv2.createLineSegmentDetector().detect(gray)[0]
    if found is not None:
        # An end may lie just past the last row or column of the picture.
        h,w = gray.shape[:2]
        found = np.clip(found,0,np.float32([w-1,h-1,w-1,h-1]))
    return found


def lines_known(gray,found):
    """Take over the edges another thread has already found in this picture."""
    _lines.last = gray,found


def grass(rgb):
    """Pitch surface at quarter size; lines and players are filtered out, boards are not."""
    small = cv2.resize(rgb,(160,90),interpolation=cv2.INTER_AREA)
    h,s,v = cv2.split(cv2.cvtColor(small,cv2.COLOR_RGB2HSV))
    return cv2.medianBlur(((h>30)&(h<70)&(s>60)&(v>50)&(v<210)).astype("uint8"),3)


def anchor(gray,segments=None,rgb=None,base=BASE):
    if segments is None:
        segments = line_segments(gray)
    if segments is None:
        return None
    light = cv2.subtract(gray,cv2.blur(gray,(13,13)))
    marks = cv2.dilate((light>17).astype("uint8"),np.ones((9,9),"uint8"))
    lines = []
    for x,y,u,v in segments.reshape(-1,4):
        if y>v:
            x,y,u,v = u,v,x,y
        if max(x,u)<6 or min(x,u)>634 or v-y<48 or abs(x-u)>(v-y)*1.12:
            continue
        slope = (u-x)/(v-y)
        ys = np.linspace(y,v,20).astype(int)
        xs = np.clip(np.rint(x+slope*(ys-y)).astype(int),0,639)
        if marks[ys,xs].mean()>.82:
            lines.append((v-y,x,y,slope))
    best, mapping, turf = .53,None,None
    angles = np.linspace(0,2*np.pi,48,endpoint=False)
    for length,x,y,slope in sorted(lines,reverse=True)[:8]:
        # Penalty box corner: a long line starting at a perpendicular marking.
        for side in (-1,1):
            if not 27<y<170 or (x-320)*side < -150 or side*slope<-.32:
                continue
            if not 6<x<634 or gray[round(y)-21:round(y)-6,round(x)-5:round(x)+6].std()>24:
                continue
            xx = np.rint(x+side*np.arange(10,105,4)).astype(int)
            xx = xx[(xx>0)&(xx<640)]
            strip = marks[round(y)-4:round(y)+5]
            if len(xx)<12 or strip[:,xx].max(axis=0).mean()<.68:
                continue
            opposite = np.rint(x-side*np.arange(10,65,4)).astype(int)
            opposite = opposite[(opposite>0)&(opposite<640)]
            if len(opposite)>6 and strip[:,opposite].max(axis=0).mean()>.55:
                continue
            if marks[round(y)-26:round(y)-9, np.clip(round(x-17*slope),0,639)].mean()>.5:
                continue
            # A six-yard box is narrower and starts closer to the near sideline.
            if abs(slope)>.9 or (side*slope>.38 and y>132):
                continue
            view = Projection(x,y,slope,base+ROW*y,52.5+36*side,13.84)
            if rgb is not None:
                turf = grass(rgb) if turf is None else turf
                if not grass_inside(view,turf):
                    continue
            return view
        # A halfway line near the image edge leans as much as a goal line.
        # Its circle lies on grass; behind a goal line there are boards.
        if abs(slope)>(.52 if rgb is None else .8):
            continue
        # Match both halves of a centre circle around a candidate halfway line.
        cy = np.repeat(np.arange(55,291,5),5)[:,None]
        scale = (base+ROW*cy)*np.resize([.92,.96,1.,1.04,1.08],cy.shape)
        across = 9.15*np.sin(angles)
        yy = cy+across*scale**2/(HEIGHT-across*scale*GROW)
        xx = x+slope*(yy-y)+9.15*(scale+GROW*(yy-cy))*np.cos(angles)
        valid = (xx>3)&(xx<637)&(yy>40)&(yy<320)
        hits = marks[np.clip(yy.round().astype(int),0,359),np.clip(xx.round().astype(int),0,639)]*valid
        counts = valid.sum(axis=1)
        scores = hits.sum(axis=1)/np.maximum(24,counts)
        i = scores.argmax()
        if scores[i]>best and counts[i]>=22:
            if rgb is not None:
                turf = grass(rgb) if turf is None else turf
                on = valid[i]
                if turf[(yy[i][on]//4).astype(int),(xx[i][on]//4).astype(int)].mean()<.88:
                    continue
            center = float(cy[i,0])
            view = Projection(x+slope*(center-y),center,slope,float(scale[i,0]),52.5,34.)
            if rgb is not None and not reaches_touchline(view,turf):
                continue
            best,mapping = scores[i],view
    return mapping


def grass_inside(view,turf):
    """Grass deep inside the box, as in front of it.

    The six-yard line and the foot of the advertising boards pass for the front
    of the box, but then the goal, the boards and the crowd are inside.
    """
    side = 1 if view.field_x>52.5 else -1
    shares = []
    for depths in ((8,10,12,14),(-2,-5,-8,-11)):
        spots = [(view.column(view.field_x+side*d,y),y) for y in map(view.row,range(15,53,3)) for d in depths]
        # Leave out what is off the picture or under the scoreboard.
        spots = [turf[int(y)//4,int(x)//4] for x,y in spots if 4<x<636 and 4<y<356 and not (y<56 and x<230)]
        shares.append(np.mean(spots) if len(spots)>=6 else None)
    inside,front = shares
    return inside is None or inside>=.82*(1 if front is None else front)


def reaches_touchline(view,turf):
    """Grass all along the halfway line up to the far touchline.

    The arc of a penalty box passes for the centre circle, but then the
    supposed halfway line runs on over the advertising boards.
    """
    ys = np.linspace(view.row(4),view.y,24)
    xs = np.array([view.column(52.5,y) for y in ys])
    # Leave out what is off the picture or under the scoreboard.
    keep = (ys>4)&(xs>2)&(xs<637)&~((ys<52)&(xs<200))
    if keep.sum()<6:
        return True
    return turf[(ys[keep]//4).astype(int),(xs[keep]//4).astype(int)].mean()>=.85


def painted_corners(box):
    """Both ends of the front line were found, neither was extrapolated."""
    far,near = float(box.corners[0,1]),float(box.corners[3,1])
    return far>=20 and near<=350 and abs(near-far-330)>1.5


def complete(box,base=BASE):
    """Place an unseen corner where this camera would show it."""
    if box is None or painted_corners(box):
        return box
    a,far,near,b = box.corners.astype(float)
    slope = (b[0]-a[0])/(b[1]-a[1])
    if a[1]<20:
        low = b[1]
        top = low-box_height(base+ROW*low,False)
    else:
        top = a[1]
        low = top+box_height(base+ROW*top)
    scale = corner_scale(low-top)
    goal = (near[0]-far[0])/(near[1]-far[1])
    corners = []
    for y,ppm in ((top,scale),(low,scale+GROW*(low-top))):
        front = a[0]+slope*(y-a[1])
        width = box.side*16.5*ppm
        # Keep a fitted goal line, unless it is only a default guess.
        fitted = far[0]+goal*(y-far[1])-front
        corners.append((front,y,front+(fitted if .8<fitted/width<1.25 else width)))
    (ax,ay,fx),(bx,by,nx) = corners
    return PenaltyOutline(box.side,np.float32([[ax,ay],[fx,ay],[nx,by],[bx,by]]),box.stamp)


def from_outline(box,base=BASE):
    """Ground plane from the fitted front line and its best visible corner.

    Same camera model as anchor(), so both agree on distances.
    """
    (ax,ay),_,_,(bx,by) = box.corners.astype(float)
    slope = (bx-ax)/(by-ay)
    if 27<ay<190:
        x,y,lateral = ax,ay,13.84
    elif 190<by<335:
        x,y,lateral = bx,by,54.16
    else:
        return None
    if not -20<x<660 or abs(slope)>1:
        return None
    scale = base+ROW*y
    if painted_corners(box):
        scale = corner_scale(by-ay)+GROW*(y-ay)
    return Projection(x,y,slope,scale,52.5+36*box.side,lateral)


def track_visible(rgb):
    """The pink running track is a camera cue, not a league identifier."""
    r,g,b = cv2.split(rgb[:110:2,::4].astype(np.int16))
    pink = (r>145)&(r>g+24)&(r<g+85)&(b>98)&(abs(g-b)<16)
    return np.count_nonzero(pink.mean(axis=1)>.42)>=3


def align_front(gray,box):
    """Refit both ends to a narrow white stripe during a camera pan."""
    a,b = box.corners[[0,3]]
    ys = np.linspace(max(12,a[1]+5),min(331,b[1]-5),64)
    if ys[-1]-ys[0]<70:
        return None
    xs = a[0]+(ys-a[1])*(b[0]-a[0])/(b[1]-a[1])
    offsets = np.arange(-31,32)
    cols = np.rint(xs[:,None]+offsets).astype(int)
    rows = np.rint(ys).astype(int)[:,None]
    sample = gray[rows,cols.clip(0,639)].astype(np.int16)
    ridge = sample[:,5:-5]-np.maximum(sample[:,:-10],sample[:,10:])
    ridge[(cols[:,5:-5]<6)|(cols[:,5:-5]>633)] = 0
    score = cv2.blur(np.clip(ridge,0,32).astype(np.float32),(3,17))
    best = score.argmax(axis=1)
    valid = score.max(axis=1)>5
    if valid.sum()<32:
        return None
    delta = (best-26).astype(float)
    centre = np.median(delta[valid])
    valid &= abs(delta-centre)<7
    if valid.sum()<30 or np.ptp(ys[valid])<.52*(ys[-1]-ys[0]):
        return None
    m,c = np.polyfit(ys[valid],delta[valid],1)
    corrections = np.clip(m*np.array([a[1],b[1]])+c,-26,26)
    if abs(m)>.09:
        return None
    corners = box.corners.copy()
    corners[[0,3],0] += corrections
    # Correct a displaced near/far edge only with a long painted stripe.
    for i,j in ((0,1),(3,2)):
        x,y = corners[i]
        u,v = corners[j]
        if abs(u-x)<80 or not -20<y<380:
            continue
        xx = np.linspace(x+.08*(u-x),x+.92*(u-x),64)
        xx = xx[(xx>=0)&(xx<639)]
        if len(xx)<24:
            continue
        yy = np.rint(y+(xx-x)*(v-y)/(u-x)).astype(int)
        rows = yy[None,:]+np.arange(-28,29)[:,None]
        samples = gray[rows.clip(0,359),xx.astype(int)].astype(np.int16)
        stripe = samples[4:-4]-np.maximum(samples[:-8],samples[8:])
        support = ((stripe>7)&(rows[4:-4]>=4)&(rows[4:-4]<356)).mean(axis=1)
        k = support.argmax()
        if support[k]>.55 and support[k]>support[24]+.15:
            dy = k-24
            corners[[i,j],1] += dy
            corners[i,0] += dy*(b[0]-a[0])/(b[1]-a[1])
    return PenaltyOutline(box.side,corners,box.stamp)


class PitchMapper:
    def __init__(self):
        self.view = None
        self.outline = None
        self.seen = None
        self.travel = 0.
        self.profile = "Auto"
        self.track_until = -1.
        self.wide = False
        self.zooms = deque(maxlen=25)
        self.rivals = 0

    @property
    def base(self):
        """Zoom of this match, once a few boxes or circles agree."""
        return float(np.median(self.zooms)) if len(self.zooms)>=5 else BASE

    def learn(self,scale,y):
        zoom = scale-ROW*y
        if 5<zoom<10.5:
            self.zooms.append(zoom)

    def update(self, rgb, now, shift):
        # Propagate a recent anchor only through continuous, bounded pans.
        if shift is not None:
            self.travel += abs(shift[0])+abs(shift[1])
        if (shift is None or self.seen is None or now-self.seen>2.5
                or (now-self.seen>1.5 and self.travel>220)):
            self.view = None
        if self.view:
            p = self.view
            self.view = replace(p,x=p.x+shift[0],y=p.y+shift[1])
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        segments = line_segments(gray)
        if self.profile=="Auto" and track_visible(rgb):
            self.track_until = now+8
        self.wide = self.profile=="16" or (self.profile=="Auto" and now<self.track_until)
        box = penalty_outline(gray,segments,now,self.base)
        if box is None and self.outline and shift is not None and now-self.outline.stamp<=(
                1.2 if self.painted(gray,shift) else .55):
            old = self.outline
            box = PenaltyOutline(old.side,old.corners+np.float32(shift),old.stamp)
        elif box and self.outline and shift is not None and now-self.outline.stamp<=1.2:
            # The six-yard box can be fitted instead of the penalty area. Its
            # far corner lies well inside the box seen just before.
            old = self.outline
            moved = old.corners+np.float32(shift)
            corner = tuple(map(float,box.corners[0]))
            if box.side==old.side and cv2.pointPolygonTest(moved.astype("float32"),corner,True)>40:
                box = PenaltyOutline(old.side,moved,old.stamp)
        if self.wide and box is not None:
            aligned = align_front(gray,box)
            if aligned is not None:
                box = aligned
            elif box.stamp!=now:
                box = None
                if self.view and self.view.field_x in (16.5,88.5):
                    self.view = None
        found = anchor(gray,segments,rgb,self.base)
        gap = self.halfway(box,found,now) if box else None
        if gap is not None:
            if abs(gap)<3:
                # The supposed front edge is the halfway line itself.
                box = None
            elif gap>0:
                # A halfway line cannot run inside the box. This is usually
                # the six-yard line, so drop that map instead of the box.
                if found and found.field_x==52.5:
                    found = None
                if self.view and self.view.field_x==52.5:
                    self.view = None
        self.outline = box
        if (found and box is not None and box.stamp==now and painted_corners(box)
                and found.field_x!=52.5+36*box.side):
            # A whole box says more than one corner or half a circle.
            found = None
        if found and box is not None and self.nested(box,found):
            # That corner belongs to the six-yard box inside this area.
            found = None
        if found is None and box is not None and box.stamp==now:
            found = from_outline(box,self.base)
        if box is not None and box.stamp==now and painted_corners(box):
            self.learn(corner_scale(box.corners[3,1]-box.corners[0,1]),box.corners[0,1])
        if found and found.field_x==52.5:
            self.learn(found.scale,found.y)
        if found:
            if self.view and abs(self.view.column(52.5,180)-found.column(52.5,180))>130:
                # One odd picture is a misfit. A map that nothing confirmed
                # for a while gives way to lines seen again and again.
                self.rivals += 1
                if self.rivals<3 or now-self.seen<=.4:
                    return
            self.lock(found,now)

    def align_projection(self,rgb):
        # A goal anchor can replace the map after update(). Fit the same
        # painted stripe for the overlay, feet and ball when no outline exists.
        p = self.view
        if not self.wide or self.outline or not p or p.field_x not in (16.5,88.5):
            return
        side = 1 if p.field_x==88.5 else -1
        corners = []
        for v in (13.84,54.16):
            y = p.row(v)
            x = p.column(p.field_x,y)
            corners.extend([(x,y),(p.column(105 if side==1 else 0,y),y)])
        box = PenaltyOutline(side,np.float32(corners)[[0,1,3,2]],self.seen)
        aligned = align_front(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),box)
        if aligned:
            a,b = aligned.corners[[0,3]]
            slope = (b[0]-a[0])/(b[1]-a[1])
            self.view = replace(p,x=float(a[0]+slope*(p.y-a[1])),slope=float(slope))

    def painted(self,gray,shift):
        """Is the front line of the previous box still bright in this image?
        After a cut or cross-fade it is not, even when no motion was measured.
        """
        a,b = self.outline.corners[[0,3]]+np.float32(shift)
        hits = total = 0
        for y in np.linspace(a[1]+5,min(b[1],330),40):
            x = int(round(a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1])))
            if not 12<=x<gray.shape[1]-12 or not 0<=y<gray.shape[0]:
                continue
            row = gray[int(y)].astype(int)
            total += 1
            hits += row[x-3:x+4].max()-max(np.median(row[x-11:x-4]),np.median(row[x+5:x+12]))>=10
        return total>=15 and hits>=.6*total

    def halfway(self,box,found,now):
        """Metres from the box front to a known halfway line, goalwards."""
        middle = found if found and found.field_x==52.5 else None
        if middle is None and self.view and self.view.field_x==52.5 and now-self.seen<=1:
            middle = self.view
        if middle is None:
            return None
        a,b = box.corners[0],box.corners[3]
        front = a[0]+(b[0]-a[0])*(180-a[1])/(b[1]-a[1])
        ppm = max(6,middle.scale+GROW*(180-middle.y))
        return box.side*(middle.column(52.5,180)-front)/ppm

    @staticmethod
    def nested(box,found):
        """Does the supposed box front lie well inside the fitted box?"""
        if found.field_x!=52.5+36*box.side:
            return False
        a,b = box.corners[0],box.corners[3]
        front = a[0]+(b[0]-a[0])*(180-a[1])/(b[1]-a[1])
        ppm = max(6,found.scale+GROW*(180-found.y))
        return 6<box.side*(found.column(found.field_x,180)-front)/ppm<18

    def lock(self,found,now):
        self.view,self.seen = found,now
        self.rivals = 0
        self.travel = 0.

def penalty_depth(point,direction):
    """Signed metres inside the opponent's box, including the side edges."""
    x,y = point
    return min((x if direction==1 else 105-x)-88.5,20.16-abs(y-34))

@dataclass
class PenaltyOutline:
    side: int
    corners: np.ndarray
    stamp: float

    def __post_init__(self):
        field = np.float32([[88.5,13.84],[105,13.84],[105,54.16],[88.5,54.16]])
        if self.side<0:
            field[:,0] = 105-field[:,0]
        self.matrix = cv2.getPerspectiveTransform(self.corners.astype("float32"),field)

    def ground(self,x,y):
        m = self.matrix
        z = m[2,0]*x+m[2,1]*y+m[2,2]
        if abs(z)<1e-5:
            return None
        u = (m[0,0]*x+m[0,1]*y+m[0,2])/z
        v = (m[1,0]*x+m[1,1]*y+m[1,2])/z
        if -1<=u<=106 and 0<=v<=68:
            return min(105,max(0,u)),v


def turf_above(gray,x,y):
    # A real far corner has grass above it. Advertising boards at the
    # touchline make a halfway line look like a penalty-area corner.
    x,y = round(x),round(y)
    patch = gray[y-22:y-6,max(0,x-35):min(640,x+36)]
    return bool(patch.size and patch.std()<24)


def painted_box(gray,horizontal,segments,now):
    """Match the endpoints of a front line to painted flanks on one side."""
    best,box = 0,None
    for x,y,u,v in segments.reshape(-1,4):
        if v<y:
            x,y,u,v = u,v,x,y
        if v-y<83 or abs(u-x)>.72*(v-y) or not 45<=y<185:
            continue
        if not turf_above(gray,x,y):
            continue
        slope = (u-x)/(v-y)
        for side in (-1,1):
            if not LEAN<side*slope<.53 or side*(x-320)<-220:
                continue
            def branch(cx,cy):
                dx = np.arange(-68,345,4)
                xs = np.rint(cx+side*dx).astype(int)
                valid = (xs>5)&(xs<635)
                if (valid & (dx>0)).sum()<30:
                    return None
                tilts = np.arange(-.06,.061,.01)
                ys = np.arange(round(cy)-6,round(cy)+7)[:,None,None]
                rows = ys+np.rint(tilts[:,None]*dx).astype(int)
                hits = (horizontal[rows.clip(0,359),xs.clip(0,639)]>=5)&valid
                # Reject touchlines and halfway crossings continuing both ways.
                cross = (dx<-8)&valid
                if cross.sum()<8 or (horizontal[(round(cy)+np.arange(-15,16)).clip(0,359)[:,None],
                                                xs[cross]]>=5).any(axis=0).mean()>.65:
                    return None
                j,k = np.unravel_index(hits[:,:,dx>0].sum(axis=2).argmax(),hits.shape[:2])
                support = hits[j,k] & (dx>0)
                if support.sum()<23 or support[(dx>0)&(dx<90)].sum()<8:
                    return None
                return float(ys[j,0,0]),float(tilts[k]),int(support.sum())
            upper = branch(x,y)
            if not upper:
                continue
            lower = branch(u,v) if 210<v<350 else None
            far,tilt,n = upper
            near,near_tilt,m = lower or (far+330,tilt,0)
            if near-far<175 or (not lower and v<320 and n<34):
                continue
            score = n+m+(v-y)/6
            if score<=best:
                continue
            a,b = x+slope*(far-y),x+slope*(near-y)
            w1 = side*(.87*(near-far) if lower else 16.5*(10+.042*far))
            w2 = side*(1.78*(near-far) if lower else abs(w1)+285)
            corners = np.float32([[a,far],[a+w1,far+tilt*w1*side],
                                  [b+w2,near+near_tilt*w2*side],[b,near]])
            box = PenaltyOutline(side,corners,now)
            best = score
    return box


def refine_box(box,segments,horizontal):
    """Intersect painted flanks and goal line in the same camera frame."""
    if box is None:
        return None
    side = box.side
    a,far,near,b = box.corners.copy()
    slope = (b[0]-a[0])/(b[1]-a[1])
    def front(y):
        return a[0]+slope*(y-a[1])
    lines = segments.reshape(-1,4)
    xs,ys,us,vs = lines.T
    along = lines[(np.abs(xs-front(ys))<11)&(np.abs(us-front(vs))<11)&(np.abs(ys-vs)>55)]
    if not len(along):
        return box
    top = min(along[:,1].min(),along[:,3].min())
    bottom = max(along[:,1].max(),along[:,3].max())
    if a[1]<0 and 165<b[1]<305:
        # A player may split the front line. Recover the far flank
        # from its horizontal contrast across the grass.
        rows = np.arange(44,min(int(b[1])-110,145))
        cols = np.rint(front(rows)[:,None]+side*np.arange(12,138,3)).astype(int)
        valid = (cols>4)&(cols<635)
        response = cv2.dilate(horizontal,np.ones((5,1),np.uint8))
        strength = ((response[rows[:,None],cols.clip(0,639)]>=4)&valid).mean(axis=1)
        for idx in np.argsort(-strength)[:5]:
            cy = rows[idx]
            if strength[idx]>.58 and cy<=top+6 and abs(cy-top)<85:
                a = np.float32([front(cy),cy])
                far = a+np.float32([side*170,0])
                break
    lower = []
    for x,y,u,v in lines[(np.abs(us-xs)>100)&(np.abs(ys-vs)<15)]:
        if side*(u-x)<0:
            x,y,u,v = u,v,x,y
        if (160<y<307 and abs(x-front(y))<14 and  top+110<y
                and bottom<=y+10 and abs(v-y)<.085*abs(u-x)):
            lower.append((abs(u-x),y,(v-y)/(u-x)))
    if lower:
        _,cy,tilt = max(lower)
        b = np.float32([front(cy),cy])
        if a[1]<0 and 42<top<145 and cy-top>=120:
            a = np.float32([front(top),top])
            far = a+np.float32([side*180,0])
        near = b+np.float32([side*300,side*300*tilt])
    # Select an end line continuing beyond the area, not the six-yard box.
    goals = []
    for x,y,u,v in lines[np.abs(vs-ys)>48]:
        m = (u-x)/(v-y)
        if not .28<side*m<1.45:
            continue
        def intersect(start,end):
            tilt = (end[1]-start[1])/(end[0]-start[0])
            dx = (x+m*(start[1]-y)-start[0])/(1-m*tilt)
            return start+np.float32([dx,dx*tilt])
        f,n = intersect(a,far),intersect(b,near)
        w,h = side*(f[0]-a[0]),side*(n[0]-b[0])
        if not (115<w<370 and 1.18*w<h<2.9*w):
            continue
        if min(y,v)>f[1]-12 and max(y,v)<n[1]+12:
            continue
        if lower and (max(lower)[0]>h+28 or h>max(lower)[0]*2.25):
            continue
        # Prefer a line starting at the visible corner over a
        # parallel advertising stripe beyond the goal.
        join = min(abs(min(y,v)-n[1]),abs(max(y,v)-f[1]))
        goals.append((abs(v-y)+120*(join<8),f,n))
    if not goals:
        if not lower or a[1]<0 or max(lower)[0]<190:
            return box
        # Use a long flank reaching the end line if the goal frame
        # has broken up the slanted white stripe.
        width,_,tilt = max(lower)
        near = b+np.float32([side*width,side*width*tilt])
        far = a+(far-a)*(width*.58/abs(far[0]-a[0]))
        return PenaltyOutline(side,np.float32([a,far,near,b]),box.stamp)
    _,far,near = max(goals,key=lambda item:item[0])
    return PenaltyOutline(side,np.float32([a,far,near,b]),box.stamp)


def penalty_outline(gray,segments,now,zoom=BASE):
    """Fit a box from either end of its front edge, including cropped views."""
    if segments is None:
        return None
    # Compare a narrow line with grass above and below, even in low contrast.
    g = cv2.GaussianBlur(gray,(3,3),0).astype(np.int16)
    horizontal = g-np.maximum(np.roll(g,4,0),np.roll(g,-4,0))
    connected = painted_box(gray,horizontal,segments,now)
    if connected is not None:
        return complete(refine_box(connected,segments,horizontal),zoom)
    vertical = g-np.maximum(np.roll(g,5,1),np.roll(g,-5,1))
    vertical = cv2.dilate(vertical,np.ones((1,9),np.uint8))
    best,outline = .0,None
    checked = set()
    for x,y,u,v in segments.reshape(-1,4):
        if v<y:
            x,y,u,v = u,v,x,y
        if v-y<46 or abs(u-x)>.78*(v-y) or not 16<x<624:
            continue
        slope = float((u-x)/(v-y))
        base = float(x-slope*y)
        key = round((base+180*slope)/5),round(slope*20)
        if key in checked:
            continue
        checked.add(key)
        yy = np.arange(20,342,2)
        xx = np.rint(base+slope*yy).astype(int)
        valid = (xx>8)&(xx<632)
        line = valid & (vertical[yy,xx.clip(0,639)]>=6)
        if line.sum()<38:
            continue
        for top in (True,False):
            runs = np.flatnonzero(np.convolve(line.astype(int),np.ones(14),"valid")>=12)
            if not len(runs):
                continue
            edge = yy[runs[0]+2 if top else runs[-1]+11]
            if top and not 48<=edge<=145 or not top and not 138<=edge<=300:
                continue
            for side in (-1,1):
                if side*(base+edge*slope-320)<-170 or side*slope<LEAN:
                    continue
                # Search along the horizontal branch for the strongest corner.
                dx = np.arange(12,173,5)
                xs = np.rint(base+edge*slope+side*dx).astype(int)
                keep = (xs>5)&(xs<634)
                if keep.sum()<17:
                    continue
                dx,xs = dx[keep],xs[keep]
                ys = np.arange(edge-10,edge+11)[:,None,None]
                tilts = np.arange(-.06,.061,.01)
                test = ys+np.rint(tilts[:,None]*dx).astype(int)
                values = horizontal[test.clip(5,354),xs]
                response = (values>=6).mean(axis=2)
                j,k = np.unravel_index(response.argmax(),response.shape)
                strength = response[j,k]
                if strength<(.49 if top and line.sum()>105 else .64):
                    continue
                cy,tilt = int(ys[j,0,0]),float(tilts[k])
                cx = base+slope*cy
                if top and not turf_above(gray,cx,cy):
                    continue
                opposite = np.rint(cx-side*dx[:12]).astype(int)
                if (horizontal[(cy+np.arange(-13,14))[:,None],opposite.clip(0,639)]>=5).any(axis=0).mean()>.7:
                    continue
                if (horizontal[(cy-np.rint(tilt*dx[:12])).astype(int)[:,None]+np.arange(-2,3),opposite.clip(0,639)[:,None]].max(axis=1)>=6).mean()>.5:
                    continue
                inward = (yy-cy)*(1 if top else -1)
                support = line & (inward>=0)
                if support.sum()<(.32*(340-cy) if top else .32*cy) or (line & (inward<-10)).sum()>16:
                    continue
                score = strength+min(.55,support.sum()/180)
                if score<=best:
                    continue
                # Perspective widens the near side. The unseen edge is
                # extrapolated; the front and visible flank stay on the paint.
                far = cy if top else cy-270
                near = cy+330 if top else cy
                far_x,near_x = base+slope*far,base+slope*near
                w1 = 16.5*(10+.038*far) if top else 128
                w2 = 16.5*(12+.035*near) if not top else w1+335
                corners = np.float32([[far_x,far],[far_x+side*w1,far+tilt*w1],
                                      [near_x+side*w2,near+tilt*w2],[near_x,near]])
                outline = PenaltyOutline(side,corners,now)
                best = score
    return complete(refine_box(outline,segments,horizontal),zoom)
