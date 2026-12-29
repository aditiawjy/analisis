"""Ball observations in 640x360 coordinates. Predictions are display-only."""
from collections import deque
from math import hypot

import cv2
import numpy as np

from pitch_mapper import spot_name, penalty_depth, PenaltyOutline


def player_panel(rgb,x,y):
    """Dark horizontal player-name bars can contain a bright ball icon."""
    if rgb is None or not 285<=y<=319 or 205<x<435:
        return False
    u,v = round(x),round(y)
    strip = rgb[v-6:v+7,max(0,u-50):u+51,1]
    dark = (strip<90).mean(axis=1)
    return bool(dark.max()>.44 and dark.mean()>.24)


def surface_rejection(rgb,x,y,spot,stationary):
    """Inspect a small neighbourhood, not another full-frame segmentation."""
    u,v = round(float(x)),round(float(y))
    if not (9<=u<631 and 43<=v<319):
        return "Luar lapangan"
    if rgb is None:
        return ""
    patch = rgb[v-9:v+10,u-9:u+10].astype(np.int16)
    r,g,b = cv2.split(patch)
    white = np.minimum(np.minimum(r,g),b)
    grass = (g>r+10)&(g>b+10)&(g>38)
    if grass.sum()<55:
        return "Luar rumput"
    # A stripe or arc continues past the central blob on two sides.
    paint = (white>104)&(np.maximum(r,b)>=g-35)
    if paint[7:12,7:12].any():
        _,labels,stats,_ = cv2.connectedComponentsWithStats(paint.astype("uint8"))
        for label in np.unique(labels[7:12,7:12]):
            if label and max(stats[label,2:4])>=16 and stats[label,4]>=16:
                return "Garis lapangan"
    if spot or stationary:
        # Look for a contact shadow beneath the white core, relative to turf.
        turf = g[grass]
        if not turf.size:
            return "Luar rumput"
        dark = g[11:17,6:13]<np.median(turf)-30
        if dark.sum()<2:
            return spot or "Objek statis"
    return ""


def candidates(rgb, rows, raw, airborne=None):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bright = cv2.subtract(gray, cv2.blur(gray,(13,13)))
    red,green,blue = cv2.split(rgb)
    white = cv2.min(cv2.min(red,green),blue)
    mask = ((bright > 12) & (white > 104)).astype(np.uint8)
    mask[:42] = mask[320:] = 0
    for x,y,w,h,_ in rows:
        cv2.rectangle(mask,(int(x-w*.46),int(y-h*.55)),(int(x+w*.46),int(y+h*.29)),0,-1)
    # COCO class 32, after four box coordinates; skip HUD and player-sized boxes.
    boxes = raw[:,(0,1,2,3,36)]
    boxes = boxes[(boxes[:,4]>.018) & (boxes[:,2:4].max(axis=1)<14)].copy()
    boxes[:,1] -= 140
    for x,y,w,h,score in boxes:
        if 42<y<320 and 5<x<635 and score>.18 and mask[round(y)-3:round(y)+4,round(x)-3:round(x)+4].any():
            yield x,y,min(.99,.65+score)
    _,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    for (u,v,w,h,n),(x,y) in zip(stats[1:],centers[1:]):
        # At the far touchline the ball is only 2-4 pixels across. Compare
        # the highlight to both sides of the same stripe and check its shadow.
        if 45<v<120 and 10<u<620 and 3<=n<=19 and 2<=w<=6 and 2<=h<=5:
            a,b = round(x),round(y)
            green = rgb[b-3:b+7,a-7:a+8,1]
            peak = int(green[2:5,6:9].max())
            flank = max(int(green[2:5,:3].max()),int(green[2:5,-3:].max()))
            if (peak>=172 and peak-flank>=17 and white[b-1:b+2,a-1:a+2].max()>=120
                    and green[5:9,5:10].min()<float(np.median(green))-15
                    and min(green[:,:3].mean(),green[:,-3:].mean())>100):
                yield x,y,.76
        if not (4<=n<=42 and 2<=w<=9 and 2<=h<=8 and .55<=w/h<=1.9 and n>=.48*w*h):
            continue
        if not 9<x<631 or not 45<y<317:
            continue
        patch = rgb[v-3:v+h+3,u-3:u+w+3].astype(np.int16)
        if (patch[:,:,1]>patch[:,:,0]+12).mean()<.38:
            continue
        peak = float(white[v:v+h,u:u+w].max())
        shadow = gray[v+h:v+h+4,u-1:u+w+1].min()
        # Shadowless highlights alone cannot prove possession. Only pass
        # isolated, compact ones to the two-frame box crossing check.
        if player_panel(rgb,x,y):
            continue
        if (airborne is not None and 4<=n<=24 and max(w,h)<=6 and peak>=113
                and peak-np.median(patch.min(axis=2))>=42
                and patch[:,:,1].max()-np.median(patch[:,:,1])>=35
                and not surface_rejection(rgb,x,y,None,False)):
            near = any(abs(x-a)<r*.55+2 and abs(y-b)<t*.56+2
                       for a,b,r,t,_ in rows)
            airborne.append((x,y,near))
        support = max((b[4] for b in boxes if abs(x-b[0])<5 and abs(y-b[1])<5),default=0.)
        # A distant dribble can be only three pixels wide. Check for
        # a compact highlight just outside the boot and a local shadow.
        foot = any(4<hypot(x-px,y-py-.46*ph)<max(15,.65*ph)
                   and y>py+.28*ph for px,py,pw,ph,_ in rows)
        dribble = (foot and 5<=n<=28 and .65<=w/h<=1.55 and peak>=130
                   and peak-np.median(patch.min(axis=2))>38
                   and patch[:,:,1].max()>np.median(patch[:,:,1])+30
                   and patch[h:,:,1].min()<np.median(patch[:,:,1])-10)
        # A small free ball may cast a shadow on bright turf that is
        # still above the absolute luminance cutoff.
        if y>=120 and 4<=n<=26 and .6<=w/h<=1.65 and peak>=125 and not foot:
            green = patch[:,:,1]
            turf = np.median(green)
            if (green.max()>=turf+30 and green[h+3:,2:-2].min()<=turf-19
                    and peak>=np.median(patch.min(axis=2))+48
                    and (green>patch[:,:,0]+10).mean()>.78
                    and not any(abs(x-a)<r*.6+3 and abs(y-b)<t*.55+2
                                for a,b,r,t,_ in rows)):
                yield x,y,.85
                continue
        if peak<122 or (shadow>100 and not support and not dribble):
            continue
        # A ball typically has a compact white top and a darker contact shadow.
        # Infer local zoom from a nearby player at comparable depth.
        heights = [ph for px,py,pw,ph,_ in rows
                   if abs(y-py-.46*ph)<30 and abs(x-px)<95 and 14<=ph<=60]
        size = np.clip(.16*np.median(heights),2.5,8) if heights else 3+y/110
        fit = min(w,h)/max(w,h) - abs(max(w,h)-size)/size
        score = .32+fit*.27+min(.18,(peak-120)/300)+min(.4,5*support)
        if dribble:
            score = max(score,.74)
        if score>.44:
            yield x,y,min(.98,score)


def tile_candidates(source, engine, rows, center):
    """Zoom one overlapping tile directly from the source, not the 360p preview."""
    h,w = source.shape[:2]
    left = min(320,max(0,round(center-160)))
    x0,x1 = round(left*w/640),round((left+320)*w/640)
    y0,y1 = round(20*h/360),round(340*h/360)
    tile = cv2.resize(source[y0:y1,x0:x1],(640,640),interpolation=cv2.INTER_LINEAR)
    raw = engine.run(None,{"images":cv2.dnn.blobFromImage(tile,1/255)})[0][0].T
    boxes = raw[raw[:,36]>.035]
    boxes = boxes[boxes[:,36].argsort()[::-1]]
    accepted = []
    for row in boxes:
        u,v,bw,bh = row[:4]
        x,y = left+u/2,20+v/2
        if not (10<u<630 and 44<y<318 and 3<=bw<=21 and 3<=bh<=19 and .55<bw/bh<1.75):
            continue
        if any(hypot(x-a,y-b)<5 for a,b in accepted):
            continue
        if any(abs(x-a)<pw*.47 and -.56*ph<y-b<.31*ph for a,b,pw,ph,_ in rows):
            continue
        i,j = round(u),round(v)
        patch = tile[j-9:j+10,i-9:i+10].astype(np.int16)
        white = patch.min(axis=2)
        core = white[5:14,5:14]
        grass = (patch[:,:,1]>patch[:,:,0]+12) & (patch[:,:,1]>patch[:,:,2]+12)
        if core.max()<122 or (core>103).sum()<5 or grass.mean()<.29:
            continue
        # Reject extended white lines crossing the crop and low-contrast spots.
        if (white>110).sum(axis=0).min()>0 or (white>110).sum(axis=1).min()>0:
            continue
        if core.max()-np.median(white)<42:
            continue
        accepted.append((x,y))
        yield float(x),float(y),min(.99,.55+float(row[36]))


def local_flow(previous, rgb, prediction, rows):
    """Track a small patch both ways, then verify a visible ball in this frame."""
    x,y = map(float,prediction)
    if not (10<x<630 and 46<y<317):
        return None
    current = cv2.cvtColor(cv2.getRectSubPix(rgb,(65,65),(x,y)),cv2.COLOR_RGB2GRAY)
    origin = np.array([[[32.,32.]]],dtype="f")
    point,ok,err = cv2.calcOpticalFlowPyrLK(previous,current,origin,None,winSize=(11,11),maxLevel=2)
    if not ok[0,0] or err[0,0]>16 or not np.isfinite(point).all():
        return None
    u,v = map(float,point[0,0])
    if not (9<u<55 and 9<v<55):
        return None
    back,ok,_ = cv2.calcOpticalFlowPyrLK(current,previous,point,None,winSize=(11,11),maxLevel=2)
    if not ok[0,0] or not np.linalg.norm(back-origin)<1.4:
        return None
    x,y = x+u-32,y+v-32
    if not (10<x<630 and 46<y<317):
        return None
    if any(abs(x-a)<w*.47 and -.56*h<y-b<.31*h for a,b,w,h,_ in rows):
        return None
    patch = cv2.getRectSubPix(rgb,(15,15),(x,y))
    white = patch.min(axis=2)
    core = white[4:11,4:11]
    if core.max()<122 or not 4<=np.count_nonzero(core>103)<=39:
        return None
    if core.max()-np.median(white)<42 or (white>104).all(axis=0).any():
        return None
    if (white>104).any(axis=0).all() or (white>104).any(axis=1).all():
        return None
    return x,y,.58


class BallTracker:
    def __init__(self):
        self.trail = deque(maxlen=7)
        self.point = self.last = self.seen = None
        self.measured = False
        self.confidence = 0.
        self.corroborated = False
        self.discontinuity = False
        self.options = ()
        self.rejected = ()
        self.patch = None
        self.method = "Mencari"
        self.filter = cv2.KalmanFilter(4,2)
        self.filter.measurementMatrix = np.eye(2,4,dtype="f")
        self.filter.measurementNoiseCov = np.eye(2,dtype="f")*6

    def update(self, options, now, shift, search=None, rgb=None, rows=(),view=None,outline=None,verify=None,sure=None,local_search=None):
        if self.last is not None and (shift is None or now-self.seen>.5):
            self.__init__()
        self.corroborated = False
        self.discontinuity = False
        prediction = None
        if self.last is not None:
            dt = now-self.last
            k = self.filter
            k.transitionMatrix = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],"f")
            k.processNoiseCov = np.diag([25,25,2500,2500]).astype("f")
            state = k.statePost.copy()
            state[:2,0] += shift
            k.statePost = state
            prediction = k.predict()[:2,0]
            self.trail = deque([(x+shift[0],y+shift[1]) for x,y in self.trail],maxlen=7)
        def distance(x,y):
            return hypot(x-prediction[0],y-prediction[1]) if prediction is not None else 0.
        rejected = []
        previous = view.ground(*self.trail[-1]) if view and self.trail else None
        def accepted(option):
            x,y,_ = option
            if player_panel(rgb,x,y):
                return False
            pos = view.ground(x,y) if view else None
            reason = ""
            if option[2]<.8 and any(abs(x-px)<max(8,.32*h) and py+.23*h<y<py+.46*h+max(1,.06*h)
                                      for px,py,w,h,_ in rows):
                rejected.append((x,y,"Sepatu"))
                return False
            # A shape that is clearly a ball needs no shadow or movement.
            certain = sure is not None and sure(x,y)
            if not certain and rgb is not None and rows and 10<x<630 and 45<y<318:
                # A bright mark on flat turf has no ball shadow or nearby foot.
                u,v = round(x),round(y)
                green = rgb[v-7:v+8,u-7:u+8,1]
                near = any(hypot(x-px,y-py-.46*h)<max(20,h*.85) for px,py,w,h,_ in rows)
                if (not near and green[7:14,4:11].min()>float(np.median(green))-23
                        and green.max()-green.min()<115):
                    rejected.append((x,y,"Marka tanpa bayangan"))
                    return False
            # A raised ball can project beyond the far touchline. Allow
            # visual tracking only; ground() stays None for possession.
            airborne = (view and pos is None and 45<y<115 and option[2]>=.75
                        and view.ground(x,y+36) is not None and rgb is not None)
            if view and pos is None and not airborne:
                reason = "Luar lapangan"
            elif previous and pos and now-self.seen<=.3 and hypot(pos[0]-previous[0],pos[1]-previous[1])>2+42*(now-self.seen):
                reason = "Lintasan tidak wajar"
            elif prediction is not None and distance(x,y)>18+240*(now-self.seen) and now-self.seen<=.3:
                reason = "Lintasan tidak wajar"
            else:
                static = len(self.trail)>=3 and all(hypot(x-a,y-b)<2 for a,b in list(self.trail)[-3:])
                spot = spot_name(*pos) if pos else ""
                # The box is fitted anew in every picture and drifts less than
                # the map. A real ball still passes via its shadow.
                ground = outline.ground(x,y) if outline else None
                if ground and abs(ground[1]-34)<=2.5 and min(abs(ground[0]-11),abs(ground[0]-94))<=2:
                    spot = "Titik penalti"
                reason = surface_rejection(rgb,x,y,spot,static and not certain)
                if certain and reason=="Garis lapangan":
                    reason = ""
            if reason:
                rejected.append((x,y,reason))
            return not reason

        original = list(options)
        options = [option for option in original if accepted(option)]
        # A strong detection on a different trajectory invalidates weak foot
        # highlights. Wait for a second observation before joining play again.
        if prediction is not None and any(
                sc>=.9 and (x,y,"Lintasan tidak wajar") in rejected for x,y,sc in original):
            options = [o for o in options if o[2]>=.8]
            if not options:
                self.__init__()
                self.discontinuity = True
                self.rejected = tuple(rejected)
                return
        # Keep a coherent local track; a zoomed shoe must not steal a good lock.
        threshold = .48 if prediction is not None else .8
        flow = None
        # During reacquisition a weak first candidate cannot establish a
        # measured track. Allow the existing tile search to verify it.
        zoom = []
        if not any(score>=threshold and distance(x,y)<36 for x,y,score in options):
            if self.patch is not None and prediction is not None and rgb is not None:
                try:
                    flow = local_flow(self.patch,rgb,prediction,rows)
                except cv2.error:
                    flow = None
            if flow and accepted(flow) and (verify is None or verify(*flow[:2])):
                options.append(flow)
            elif (local_search and prediction is not None and self.trail
                  and now-self.seen<=.5 and (self.confidence>=.3 or len(self.trail)>=3)):
                # On a change of direction also check the last camera-corrected
                # position. Only classifier-confirmed points can resume the track.
                nearby = [o for o in local_search(prediction) if accepted(o)]
                if not nearby and 18<distance(*self.trail[-1])<48 and now-self.seen<=.32:
                    nearby = [o for o in local_search(self.trail[-1]) if accepted(o)]
                if not nearby and now-self.seen<=.32:
                    # A receiver can be outside the predicted patch. Search
                    # up to two distinct patches, never draw the foot as the ball.
                    feet = [(distance(px,py+.46*h),px,py+.46*h) for px,py,w,h,_ in rows]
                    checked = []
                    for gap,fx,fy in sorted(feet):
                        if nearby or len(checked)>=2:
                            break
                        if not 22<gap<min(70,18+240*(now-self.seen)):
                            continue
                        if checked and hypot(fx-checked[0][0],fy-checked[0][1])<16:
                            continue
                        checked.append((fx,fy))
                        nearby = [o for o in local_search((fx,fy))
                                  if o[2]>=.8 and hypot(o[0]-fx,o[1]-fy)<=12
                                  and distance(*o[:2])<=18+240*(now-self.seen) and accepted(o)]
                options.extend(nearby)
            if search and not any(sc>=threshold and distance(x,y)<36 for x,y,sc in options):
                center = prediction[0] if prediction is not None and now-self.seen<=.35 else None
                # Aim the existing zoom pass at the strongest candidate just
                # beyond a boot. Keep the predicted centre on a recent track.
                if center is None:
                    targets = [(score,x) for x,y,score in options if score>=.65
                               and any(.32*h<hypot(x-px,y-py-.46*h)<.9*h
                                       and abs(y-py-.46*h)<.35*h for px,py,w,h,_ in rows)]
                    if targets:
                        center = max(targets)[1]
                zoom = [option for option in search(center) if accepted(option)]
                options.extend(zoom)
        self.patch = None
        ranked = []
        for x,y,score in options:
            gap = distance(x,y)
            if prediction is not None and gap>18+240*(now-self.seen):
                lost_edge = (view and previous is None and 45<y<115 and score>=.75
                             and view.ground(*prediction) is None)
                if (score>=.85 or lost_edge) and now-self.seen>.3:
                    ranked.append((score-.18,score,x,y,True))
                else:
                    rejected.append((x,y,"Lintasan tidak wajar"))
                continue
            foot = min((hypot(x-px,y-py-.46*h) for px,py,w,h,_ in rows),default=100)
            if rows and score<.70 and prediction is None and (foot>30 or foot<4):
                continue
            bonus = .05*max(0,1-foot/25) if score>=.6 and gap<20 else 0
            ranked.append((score+bonus-gap*.005,score,x,y,False))
        self.rejected = tuple(rejected)
        self.options = tuple((x,y,score) for _,score,x,y,_ in ranked)
        self.measured = False
        self.method = "Prediksi" if prediction is not None else "Mencari"
        if not ranked:
            if prediction is not None:
                outside = not (0<=prediction[0]<640 and 0<=prediction[1]<360)
                hidden = outside or (view and view.ground(*prediction) is None) or any(
                    distance(x,y)<5 and reason!="Lintasan tidak wajar" for x,y,reason in rejected)
                self.point = None if hidden else tuple(prediction)
                if self.point is None:
                    self.method = "Mencari"
                self.confidence *= .5
                self.last = now
            return
        _,score,x,y,restart = max(ranked)
        # A plausible prediction can still drift far from the last
        # measurement. Never draw or count a jump between unrelated locks.
        if self.trail and not restart:
            a,b = self.trail[-1]
            elapsed = now-self.seen
            if hypot(x-a,y-b)>24+420*elapsed:
                restart = True
        if restart:
            self.discontinuity = True
            self.trail.clear()
            prediction = None
        if prediction is None:
            self.filter.statePost = np.array([[x],[y],[0],[0]],"f")
            self.filter.errorCovPost = np.diag([6,6,10000,10000]).astype("f")
        else:
            self.filter.correct(np.array([[x],[y]],"f"))
        self.corroborated = (not restart and score>=.8 and
                             any(hypot(x-a,y-b)<5 and sc>=.65 for a,b,sc in original) and
                             any(hypot(x-a,y-b)<5 and sc>=.65 for a,b,sc in zoom))
        self.point = (x,y)
        self.trail.append(self.point)
        self.last = self.seen = now
        self.confidence = float(score)
        self.measured = score>=.8 or (len(self.trail)>=2 and score>=.48)
        self.method = "Optical Flow" if flow==(x,y,score) else "Deteksi" if self.measured else "Kandidat"
        # Never chain local estimates without a fresh independent detection.
        if self.measured and self.method=="Deteksi" and rgb is not None:
            try:
                patch = cv2.getRectSubPix(rgb,(65,65),(float(x),float(y)))
                self.patch = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
            except cv2.error:
                self.patch = None


class BallEntries:
    """Observed crossings of the target box, independent of player possession."""
    def __init__(self):
        self.events = []
        self.waiting = []
        self.ready = True
        self.touches = deque()
        self.origins = {}
        self.locked_side = None
        self.latest = float("-inf")
        self.exit_probe = None
        self.flight = deque(maxlen=3)
        self.motion = deque(maxlen=3)
        self.trace = None
        self.air = deque(maxlen=3)
        self.observed = {"a":None,"b":None}
        self.outside = None
        self.far = None
        self.inner = []

    def note_touch(self,now,team):
        """Remember who was on the ball, before and shortly after an entry."""
        while self.touches and now-self.touches[0][0]>5:
            self.touches.popleft()
        if team is None:
            return
        for stamp,origin in self.origins.items():
            if origin[1] is None and 0<now-stamp<=2.5:
                origin[1] = team
        self.touches.append((now,team))

    def origin(self,stamp,key,end):
        """Attack, the defending side's own possession, or not known.

        The side that defends the box must be seen on the ball repeatedly,
        with the attackers absent before and after, to call it possession.
        """
        before,after = self.origins.get(stamp,((),None))
        attacker = 0 if key=="a" else 1
        if after==attacker:
            return "serangan"
        run = []
        for t,team in reversed(before):
            if team==attacker:
                break
            run.append(t)
        if len(run)>=2 and run[0]-run[-1]>=.4:
            # Wait for a possible interception before calling it possession.
            return "sendiri" if after is not None or end-stamp>2.5 else "tak_pasti"
        return "serangan" if len(run)<len(before) else "tak_pasti"

    def observe(self,tracker,now,paused=False,changed=False,touch=None):
        body = tracker.body
        mode = tracker.orientation
        if changed or paused:
            self.locked_side = None
            self.exit_probe = None
            self.touches.clear()
        self.note_touch(now,None if paused else touch)
        if changed or paused:
            self.motion.clear()
            self.flight.clear()
            self.air.clear()
            self.trace = None
            self.outside = None
            self.far = None
            self.inner = []
        # The goal side is visible before the attacking team is known. Hold
        # those entries and assign them once the direction is confirmed.
        self.ready = bool(tracker.teams and (mode.manual or (mode.confirmed and not mode.conflict)))
        if self.ready and self.waiting:
            self.events.extend((t,"a" if side==tracker.direction else "b")
                               for t,side in self.waiting if now-t<=300)
            self.events.sort()
            self.waiting.clear()
        if paused or not body:
            self.motion.clear()
            self.flight.clear()
            self.outside = None
            return
        outline = getattr(body.pitch,"outline",None)
        local = isinstance(outline,PenaltyOutline)
        view = outline if local else body.pitch.view
        # A cross-fade can report no camera motion while the view changes, so
        # a projection without a recent line anchor may belong to the old shot.
        seen = getattr(body.pitch,"seen",None)
        stale = not local and seen is not None and now-seen>.5
        if not view or stale or (not local and body.shift is None):
            self.air.clear()
            if body.shift is None:
                self.far = None
                self.inner.clear()
            self.motion.clear()
            self.flight.clear()
            self.outside = None
            return
        ball = body.ball
        if ball.discontinuity:
            self.motion.clear()
            self.air.clear()
            self.flight.clear()
            self.exit_probe = None
            self.outside = self.far = None
            self.inner.clear()
        measured = ball.measured and ball.point is not None and ball.method!="Prediksi"
        # All detectors share a single entry until a measured exit.
        if self.locked_side is not None:
            previous_side = self.locked_side
            if local and view.side!=previous_side:
                self.locked_side = None
            elif not measured or ball.discontinuity:
                return
            else:
                location = view.ground(*ball.point)
                if location is None:
                    return
                distance_out = -penalty_depth(location,previous_side)
                if distance_out<.35:
                    self.exit_probe = None
                    return
                probe = self.exit_probe
                self.exit_probe = now,local,location
                if distance_out<1.5 or now-self.latest<.85:
                    if not probe or probe[1]!=local or not 0<now-probe[0]<=.5:
                        return
                    if hypot(location[0]-probe[2][0],location[1]-probe[2][1])>2+32*(now-probe[0]):
                        return
                self.locked_side = None
                self.exit_probe = None
        if local:
            side = view.side
            source = (tuple(tracker.teams),tracker.direction,side,True)
            key = "a" if side==tracker.direction else "b"
            path = self.crossing_path(ball,view,now,source)
            if not path:
                path = self.check_flight(ball,view,now,source,measured)
            if not path:
                path = self.check_cross(ball,view,now,source,body.shift)
            if path:
                self.outside = None
                if now-self.latest>.65:
                    self.record(now,key,side,*path)
                self.motion.clear()
                self.flight.clear()
                return
        else:
            self.motion.clear()
            self.flight.clear()
        if not measured:
            return
        point = view.ground(*ball.point)
        if point is None or not 0<point[0]<105:
            self.flight.clear()
            self.outside = None
            return
        side = view.side if local else (1 if point[0]>52.5 else -1)
        source = (tuple(tracker.teams),tracker.direction,side,local)
        depth = penalty_depth(point,side)
        key = "a" if side==tracker.direction else "b"
        if self.reappeared(now,point,side,local,(tuple(tracker.teams),tracker.direction)):
            start = self.far[1]
            self.outside = None
            if now-self.latest>.65:
                self.record(now,key,side,start,point,local)
            return
        if depth>=-12:
            self.observed[key] = now
        if depth>=.2:
            self.exit_probe = None
        if depth<=-.35:
            self.outside = now,source,point,view
        elif depth>=.2 and self.outside:
            stamp,previous,start,last = self.outside
            self.outside = None
            dt = now-stamp
            if previous!=source or not 0<dt<=.55:
                return
            if local and (abs(view.corners[0,1]-last.corners[0,1])>=28
                          or abs(view.corners[0,0]-last.corners[0,0])>=95
                          or abs(view.corners[3,0]-last.corners[3,0])>=160):
                return
            distance = hypot(point[0]-start[0],point[1]-start[1])
            if now-self.latest>.35 and .7<=distance<=min(15,2+38*dt):
                self.record(now,key,side,start,point,local)

    def reappeared(self,now,point,side,local,source):
        """Clearly outside, briefly hidden, then clearly inside twice.

        Players often cover the ball exactly while it crosses the line.
        """
        depth = penalty_depth(point,side)
        if depth<=-1.5:
            self.far,self.inner = (now,point,source),[]
            return False
        if self.far is None or self.far[2]!=source or now-self.far[0]>3:
            self.far,self.inner = None,[]
            return False
        if depth<1.5 or not local:
            return False
        dt = now-self.far[0]
        if hypot(point[0]-self.far[1][0],point[1]-self.far[1][1])>4+32*dt:
            return False
        self.inner = [q for q in self.inner if now-q[0]<=.8]
        steady = any(now-t>=.12 and hypot(point[0]-x,point[1]-y)<=2+32*(now-t) for t,x,y in self.inner)
        self.inner.append((now,*point))
        return steady

    def record(self,now,key,side,start,point,local=True):
        # Do not reuse the same kick in another detector.
        self.motion.clear()
        self.air.clear()
        self.flight.clear()
        self.outside = None
        self.locked_side = side
        self.latest = now
        self.exit_probe = None
        self.far,self.inner = None,[]
        self.origins[now] = [tuple(r for r in self.touches if r[0]<now),None]
        if self.ready:
            self.events.append((now,key))
        else:
            self.waiting.append((now,side))
        self.observed[key] = now
        self.trace = (now,side,start,point) if local else None

    def crossing_path(self,ball,view,now,source):
        """Check a moving highlight against the front or side stripe.
        No possession is inferred from these independent image measurements.
        """
        side = view.side
        a,f,n,b = view.corners
        slope = (b[0]-a[0])/(b[1]-a[1])
        if self.motion:
            stamp,old,_,previous,_ = self.motion[-1]
            if (source!=old or not 0<now-stamp<=.38 or
                    abs(previous[0]-a[0]-slope*(previous[1]-a[1]))>95):
                self.motion.clear()
        points = []
        for x,y,near in getattr(ball,"airborne",()):
            if not 42<x<598 or not 60<y<300:
                continue
            front = side*(x-a[0]-slope*(y-a[1]))
            top = y-a[1]-(x-a[0])*(f[1]-a[1])/(f[0]-a[0])
            bottom = b[1]-y+(x-b[0])*(n[1]-b[1])/(n[0]-b[0])
            if min(front,top,bottom)<-130:
                continue
            points.append((front,top,bottom,near,(x,y)))
        self.motion.append((now,source,points,a,view))
        if len(self.motion)<3:
            return None
        (t,_,starts,_,first),(u,_,middle,_,_),_ = self.motion
        if now-t>.65:
            return None
        for c in points:
            if c[3] or min(c[:3])<5:
                continue
            end = view.ground(*c[4])
            if not end or penalty_depth(end,side)<.3:
                continue
            # The painted penalty spot looks like a ball without a shadow.
            if abs(end[1]-34)<=5 and abs(end[0]-(94 if side>0 else 11))<=2:
                continue
            for b0 in middle:
                if b0[3]:
                    continue
                for a0 in starts:
                    for k in range(3):
                        if a0[k]>-6 or min(a0[j] for j in range(3) if j!=k)<3:
                            continue
                        v1 = (b0[k]-a0[k])/(u-t)
                        v2 = (c[k]-b0[k])/(now-u)
                        if not (90<v1<680 and 80<v2<680 and .42<v2/v1<2.2):
                            continue
                        # Require actual image motion as well as field motion.
                        normal = (side,0) if k==0 else (0,1 if k==1 else -1)
                        dx,dy = normal
                        def step(p,q):
                            x,y = p[4]
                            r,s = q[4]
                            return dx*(r-x)+dy*(s-y),dx*(s-y)-dy*(r-x)
                        h,j = step(a0,b0)
                        m,l = step(b0,c)
                        if min(h,m)<10 or abs(j)>h or abs(l)>m or abs(j/h-l/m)>.75:
                            continue
                        start = first.ground(*a0[4])
                        if start and penalty_depth(start,side)<-.25:
                            return start,end
        return None

    def check_cross(self,ball,view,now,source,shift):
        """A high ball has no shadow and often is first seen already inside.
        Follow three evenly moving sightings in the image, then extend the
        path backwards to the front line. Ground projection is not used.
        """
        if self.air:
            stamp,old = self.air[-1][:2]
            if old!=source or shift is None or not 0<now-stamp<=.35:
                self.air.clear()
        points = [(x,y) for x,y,near in getattr(ball,"airborne",())
                  if not near and 42<x<598 and 60<y<300]
        self.air.append((now,source,points,(0.,0.) if shift is None else (shift[0],shift[1])))
        if len(self.air)<3:
            return None
        (t,_,starts,_),(u,_,middle,first),(_,_,ends,second) = self.air
        # Speckles on the turf stay put. Never chain them into a flight.
        def fixed(p,q,move):
            return hypot(q[0]-p[0]-move[0],q[1]-p[1]-move[1])<5
        both = first[0]+second[0],first[1]+second[1]
        still = [q for q in middle if any(fixed(p,q,first) for p in starts) or any(fixed(q,r,second) for r in ends)]
        ends = [r for r in ends if not any(fixed(q,r,second) for q in middle) and not any(fixed(p,r,both) for p in starts)]
        starts = [p for p in starts if not any(fixed(p,q,first) for q in middle)]
        middle = [q for q in middle if q not in still]
        side = view.side
        a,f,n,b = view.corners
        slope = (b[0]-a[0])/(b[1]-a[1])
        def edges(x,y):
            return (side*(x-a[0]-slope*(y-a[1])),
                    y-a[1]-(x-a[0])*(f[1]-a[1])/(f[0]-a[0]),
                    b[1]-y+(x-b[0])*(n[1]-b[1])/(n[0]-b[0]))
        for x,y in ends:
            end = edges(x,y)
            if min(end)<5:
                continue
            for mx,my in middle:
                vx,vy = (x-mx-second[0])/(now-u),(y-my-second[1])/(now-u)
                speed = hypot(vx,vy)
                if not 90<speed<600:
                    continue
                for sx,sy in starts:
                    wx,wy = (mx-sx-first[0])/(u-t),(my-sy-first[1])/(u-t)
                    if hypot(vx-wx,vy-wy)>.35*speed:
                        continue
                    ox,oy = sx+first[0]+second[0],sy+first[1]+second[1]
                    start = edges(ox,oy)
                    rates = [(q-p)/(now-t) for p,q in zip(start,end)]
                    # Moving inwards, and on the front line at most 0.5 s
                    # before, or on either flank at most 0.3 s before.
                    if any(rate>60 and p-back*rate<0
                           for p,rate,back in zip(start,rates,(.5,.3,.3))):
                        begin,finish = view.ground(ox,oy),view.ground(x,y)
                        if begin and finish:
                            self.air.clear()
                            return begin,finish

    def check_flight(self,ball,view,now,source,measured):
        # Require two isolated observations inside after a possible kick.
        # Compare field positions so that camera panning cancels out.
        side = view.side
        if self.flight:
            stamp,old,_,_,corner = self.flight[-1]
            dx,dy = view.corners[0]-corner
            if old!=source or not 0<now-stamp<=.4 or abs(dx)>95 or abs(dy)>28:
                self.flight.clear()
        outside,inside = [],[]
        points = [(*ball.point,False)] if measured else getattr(ball,"airborne",())
        for x,y,near in points:
            point = view.ground(x,y)
            if not point:
                continue
            goal = point[0] if side<0 else 105-point[0]
            if hypot(goal-11,point[1]-34)<2.8:
                continue
            if 17.1<goal<27 and abs(point[1]-34)<17:
                outside.append(point)
            elif not near and 0<goal<16 and penalty_depth(point,side)>.4:
                inside.append(point)
        if not outside and not inside:
            return None
        self.flight.append((now,source,outside,inside,view.corners[0]))
        if len(self.flight)<3:
            return None
        (t,_,starts,_,_), (u,_,_,middle,_), _ = self.flight
        if len(middle)!=1 or len(inside)!=1 or now-t>.75:
            return None
        b,c = middle[0],inside[0]
        speed = side*(c[0]-b[0])/(now-u)
        if not 9<speed<44 or abs(c[1]-b[1])>2:
            return None
        for a in starts:
            initial = side*(b[0]-a[0])/(u-t)
            if 10<initial<44 and .45<speed/initial<1.6 and abs(b[1]-a[1])<2:
                return a,c

    def count(self,kind,seconds,end):
        found = [key for t,key in self.events
                 if end-seconds<t<=end and self.origin(t,key,end)==kind]
        return found.count("a"),found.count("b")

    def stats(self,end):
        result = {}
        for window,seconds in (("30s",30),("60s",60),("laga",float("inf"))):
            counts = {"a":0,"b":0}
            # Possession belongs to the side that guards the box.
            kinds = {f"{kind}_{key}":0 for kind in ("serangan","sendiri","tak_pasti") for key in "ab"}
            for stamp,key in self.events:
                if end-seconds<stamp<=end:
                    counts[key] += 1
                    kind = self.origin(stamp,key,end)
                    owner = {"a":"b","b":"a"}[key] if kind=="sendiri" else key
                    kinds[f"{kind}_{owner}"] += 1
            counts["total"] = sum(counts.values())
            for key,count in (*counts.items(),*kinds.items()):
                result[f"bola_masuk_{key}_{window}"] = count
        return result
