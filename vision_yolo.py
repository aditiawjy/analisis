"""Local YOLO11 person detection. Images never leave the machine."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib
import time
import warnings

import cv2
import numpy as np

import ball_check
from ball_tracker import BallTracker, candidates, tile_candidates
from flat_model import CUT, flat
from pitch_mapper import ROW, PitchMapper, Projection, find_lines, line_segments, lines_known

MODEL = Path(__file__).with_name("models") / "yolo11n.onnx"
DIGEST = "5ad2aa77f7f678c06880f024444cb02f5eb53f991b4a64c819805c6c701fc9b8"


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Checksum YOLO11n tidak sesuai")
    def options():
        o = ort.SessionOptions()
        o.enable_mem_pattern = False
        o.intra_op_num_threads = 3
        o.log_severity_level = 3
        return o
    providers = [p for p in ("DmlExecutionProvider","CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    engine = ort.InferenceSession(str(MODEL), options(), providers=providers)
    try:
        engine.flat = ort.InferenceSession(flat(data), options(), providers=providers)
    except Exception as error:          # the square one finds the same, only slower
        print(f"Model ringan tidak bisa dipakai: {error}",flush=True)
    return engine


@lru_cache(maxsize=1)
def worker():
    return ThreadPoolExecutor(max_workers=1,thread_name_prefix="yolo")


@lru_cache(maxsize=1)
def helpers():
    return ThreadPoolExecutor(max_workers=2,thread_name_prefix="gambar")


def small(source):
    return cv2.resize(source,(640,360),interpolation=cv2.INTER_AREA)


def persons(rgb, engine):
    """The raw output of the detector for a picture of 640x360, which stands at row 140."""
    light = vars(engine).get("flat")
    border = 140-CUT if light else 140
    padded = cv2.copyMakeBorder(rgb,border,border,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
    return (light or engine).run(None,{"images":cv2.dnn.blobFromImage(padded,1/255)})


class Ahead:
    """The next picture. What needs nothing of the picture before it is done while that one is still worked out."""
    def __init__(self, source, engine):
        self.source = source
        self.rgb = small(source)
        self.gray = cv2.cvtColor(self.rgb,cv2.COLOR_RGB2GRAY)
        self.output = worker().submit(persons,self.rgb,engine)
        self.lines = helpers().submit(find_lines,self.gray)
        check = ball_check.load()
        self.spots = helpers().submit(check.bright_spots,source) if check else None


def end_lines(gray, grass):
    """Projected goal lines crossing the far touchline, in mirrored coordinates."""
    segments = line_segments(gray)
    if segments is None:
        return {}
    edges = {}
    for x,y,u,v in segments.reshape(-1,4):
        if v<y:
            x,y,u,v = u,v,x,y
        if not (36<y<89 and v-y>45 and .72<abs(u-x)/(v-y)<1.48):
            continue
        side = 1 if u>x else -1
        if (x-320)*side<120 or (u-320)*side<205:
            continue
        # An actual end line starts near the far touchline. Penalty and
        # halfway lines may share its slope but continue inside the pitch.
        above = grass[int(y)-22:int(y)-4,int(x)-4:int(x)+5]
        if cv2.countNonZero(above)>.66*above.size:
            continue
        # Require a light marking with grass immediately inside the field.
        t = np.linspace(.1,.9,20)
        xx = np.rint(x+t*(u-x)).astype(int)
        yy = np.rint(y+t*(v-y)).astype(int)
        peak = np.maximum.reduce([gray[yy,(xx+k).clip(0,639)] for k in (-2,-1,0,1,2)])
        contrast = peak.astype(float)-gray[yy,xx-6*side]
        if np.median(contrast)<25:
            continue
        slope = abs(u-x)/(v-y)
        intercept = side*(x-320)-slope*y
        if side not in edges or intercept+100*slope<edges[side][0]+100*edges[side][1]:
            edges[side] = (intercept,slope)
    return edges if len(edges)==1 else {}


def lying_people(output, field):
    """People stretched out on the grass, such as a keeper who dived for the ball.

    Their boxes are wider than tall, so people() leaves them out.
    """
    raw = output[:,:5]
    raw = raw[(raw[:,4]>.12) & (raw[:,3]>=9) & (raw[:,3]<=36) & (raw[:,2]>=raw[:,3]) & (raw[:,2]<=2.8*raw[:,3])]
    if not len(raw):
        return []
    boxes = raw[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    found = []
    for idx in cv2.dnn.NMSBoxes(boxes.tolist(),raw[:,4].tolist(),.12,.3):
        x,y,w,h,score = map(float,raw[idx])
        y -= 140
        if 5<x<635 and 45<y<321 and field[round(y),round(x)]>=130:
            found.append((x,y,w,h,score))
    return found


def close_up(raw):
    """YOLO person boxes in the padded 640 px detector image."""
    people = raw[(raw[:,4]>=.48) & (raw[:,0]>30) & (raw[:,0]<610)
                 & (raw[:,1]>180) & (raw[:,1]<460)]
    return bool(np.any((people[:,3]>=95) & (people[:,2]>=28)) and
                np.count_nonzero((people[:,3]>=12) & (people[:,3]<=54))<4)


def people(rgb, engine, balls=None, airborne=None, lying=None, low=None, ahead=None):
    """Everybody on the pitch. low: gets everyone surely seen at the bottom of the picture, also beside the pitch."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    grass = cv2.inRange(hsv,(24,63,30),(87,255,255))
    if cv2.countNonZero(grass) < .52*grass.size:
        return None
    field = cv2.blur(grass,(37,37))
    # The graphics chip works on its own; look for lines in the meantime.
    pending = ahead.output if ahead else worker().submit(persons,rgb,engine)
    if ahead:
        lines_known(ahead.gray,ahead.lines.result())
    edges = end_lines(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),grass)
    output = pending.result()[0][0].T
    raw = output[:,:5]
    # Filter before normal player-height limits discard the close-up keeper.
    if close_up(raw):
        return None
    raw = raw[(raw[:,4]>.1) & (raw[:,3]>=12) & (raw[:,3]<=54)]
    boxes = raw[:,:4].copy()
    boxes[:,:2] -= boxes[:,2:]/2
    rows = []
    for idx in cv2.dnn.NMSBoxes(boxes.tolist(),raw[:,4].tolist(),.1,.38):
        x,y,w,h,score = map(float,raw[idx])
        y -= 140
        if low is not None and score>=.3 and 5<x<635 and 240<y<350 and .16<w/h<1.26:
            low.append((x,y,w,h,score))
        if not (5<x<635 and 45<y<321 and .16<w/h<1.26):
            continue
        # Far touchline players can have advertising behind their heads.
        # Require turf under both boots and a confident detection in that case.
        far = h<26 and y<150 and score>=.24
        if h<15 and not far:
            continue
        if field[round(y),round(x)]<145 or field[round(y+h*.35),round(x)]<132:
            if not far or field[round(y+.65*h),round(x)]<150:
                continue
        side = 1 if x>320 else -1
        if side in edges and y<180:
            base,slope = edges[side]
            if side*(x-320)>base+slope*(y+h*.47)+4:
                continue
        rows.append((x,y,w,h,score))
    if balls is not None:
        balls.extend(candidates(rgb,rows,output,airborne))
    if lying is not None:
        lying.extend(lying_people(output,field))
    return rows


def pitch_marks(high, rows):
    """Keep bright field markings, excluding player silhouettes."""
    lines = np.maximum(high-15, 0)
    for x,y,w,h,_ in rows:
        cv2.rectangle(lines, (int(x-.65*w-20),int(y-.6*h-65)),
                      (int(x+.65*w-20),int(y+.6*h-65)),0,-1)
    return lines


def camera_shift(old, new, old_marks, marks, previous_shift=None):
    shift, confidence = cv2.phaseCorrelate(old,new)
    if not np.isfinite((*shift,confidence)).all():
        return None
    if confidence < .16 and cv2.countNonZero(old_marks)>100 and cv2.countNonZero(marks)>100:
        # Reject ambiguous repeated stripes and unreliable matches on scene cuts.
        padded = cv2.copyMakeBorder(marks,60,60,170,170,cv2.BORDER_CONSTANT)
        corr = cv2.matchTemplate(padded,old_marks,cv2.TM_CCORR_NORMED)
        _,peak,_,(x,y) = cv2.minMaxLoc(corr)
        cv2.circle(corr,(x,y),12,0,-1)
        line_shift = x-170,y-60
        _,second,_,(sx,sy) = cv2.minMaxLoc(corr)
        distance = np.linalg.norm(np.subtract(shift,line_shift))
        if peak>=.24 and peak-second>.025 and distance<19:
            return line_shift
        # A near tie is usable only if both phase and recent motion agree.
        if peak>=.30 and distance<10 and previous_shift is not None:
            alternative = sx-170,sy-60
            if (np.linalg.norm(np.subtract(previous_shift,line_shift))<10 and
                    np.linalg.norm(np.subtract(shift,alternative))>16):
                return line_shift
    if confidence>=.08 and abs(shift[0])<175 and abs(shift[1])<65:
        return shift
    return None


def goal_keeper(rgb, rows, pitch=None, now=None):
    """Find the goal-area L corner and an isolated person inside it.

    Coordinates are normalized to 640x360. Side -1 means goal on left.
    Require the keeper to be on the goal side of the six-yard line.
    """
    candidates = [(x,y,h) for x,y,w,h,score in rows
                  if (x<160 or x>480) and 90<y<270 and score>.17]
    if not candidates:
        return None
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    segments = line_segments(gray)
    if segments is None:
        return None
    lines = segments.reshape(-1,4)
    horizontal = [v for v in lines if abs(v[2]-v[0])>28 and abs(v[3]-v[1])<6]
    hits = []
    anchors = []
    for x,y,u,v in lines:
        if v<y:
            x,y,u,v = u,v,x,y
        if not (74<y<193 and 48<v-y<195 and .20<abs(u-x)/(v-y)<1.25):
            continue
        side = 1 if u>x else -1
        # A worn or occluded six-yard line may be split at its midpoint.
        # Require an aligned continuation before accepting a shortened edge.
        if 135<y<193 and 48<v-y<=85 and .30<abs(u-x)/(v-y)<.65:
            for a,b,c,d in lines:
                if d<b:
                    a,b,c,d = c,d,a,b
                if (d-b>40 and abs(b-v)<12 and abs(a-u)<10
                        and abs((c-a)/(d-b)-(u-x)/(v-y))<.09):
                    u,v = c,d
                    break
        # Wide camera. Match the six-yard line to the penalty area edge,
        # even when the keeper is briefly occluded.
        if 135<y<215 and v-y>85 and .30<abs(u-x)/(v-y)<.65:
            for a,b,c,d in lines:
                if abs(d-b)<80 or not min(b,d)-60<y<max(b,d):
                    continue
                slope = (c-a)/(d-b)
                edge = a+slope*(y-b)
                scale = side*(x-edge)/11
                if abs(slope)>.24 or not 14<scale<21:
                    continue
                if not any(abs(f-h)<7 and abs(e-j)>32 and abs(f-y)<8
                           and min(abs(e-x),abs(j-x))<32 for e,f,j,h in horizontal):
                    continue
                anchors.append(Projection(edge,y,slope,scale,52.5+36*side,24.84))
                for kx,ky,kh in candidates:
                    if (12<ky-y<90 and 0<side*(kx-x-(u-x)*(ky-y)/(v-y))<125
                            and not any(abs(xx-kx)<40 and abs(yy-ky)<45 and (xx,yy)!=(kx,ky)
                                        for xx,yy,*_ in rows)):
                        hits.append((side,kx,ky))
        # On a cropped goal the horizontal six-yard marking may be lost.
        # Validate against the more distant, nearly vertical penalty line.
        if 78<y<120 and 52<v-y<125 and .38<abs(u-x)/(v-y)<1.1 and side*(x-320)>80:
            for kx,ky,kh in candidates:
                if not (y+14<ky<v+8 and 0<side*(kx-x-(u-x)*(ky-y)/(v-y))<90):
                    continue
                if any(abs(xx-kx)<55 and abs(yy-ky)<50 and (xx,yy)!=(kx,ky)
                       for xx,yy,*_ in rows):
                    continue
                for a,b,c,d in lines:
                    if abs(d-b)<70 or not min(b,d)<ky<max(b,d):
                        continue
                    slope = (c-a)/(d-b)
                    edge = a+slope*(y-b)
                    # Six-yard and penalty lines are 11 metres apart.
                    scale = side*(x-edge)/11
                    if abs(slope)<.40 and 10<scale<16:
                        hits.append((side,kx,ky))
                        anchors.append(Projection(edge,y,slope,scale,52.5+36*side,24.84))
        if side*(x-320)<48:
            continue
        # Reject the longer penalty box and advertising edges.
        if not any(abs(b-y)<6 and abs(d-y)<7 and
                   min(abs(a-x),abs(c-x))<10 and max((a-x)*side,(c-x)*side)>27
                   for a,b,c,d in horizontal):
            continue
        for kx,ky,kh in candidates:
            if not (side*(kx-320)>160 and 12<ky-y<105 and ky<v+12):
                continue
            line_x = x+(u-x)*(ky-y)/(v-y)
            depth = side*(kx-line_x)
            if not -6<depth<109:
                continue
            if any(abs(xx-kx)<40 and abs(yy-ky)<45 and (xx,yy)!=(kx,ky)
                   for xx,yy,*_ in rows):
                continue
            hits.append((side,kx,ky))
    if anchors and pitch is not None and now is not None and len({p.field_x for p in anchors})==1:
        pitch.lock(min(anchors,key=lambda p:abs(p.scale-(pitch.base+ROW*p.y))),now)
    return hits[0] if len(set(hits))==1 else None


def is_pink(torso,masks,roi,votes):
    """Red and white stripes melt into pale pink on a small shirt.

    Grass makes a truly white shirt lean to green, never to red.
    """
    if not votes.get("Putih",0)>votes.get("Merah",0) or "Merah" not in votes:
        return False
    pale = torso[masks["Putih"][roi]>0].astype(np.int16)
    return len(pale)>=4 and (pale[:,0]-pale[:,1]).mean()>=PINK


PINK = 10


def red_or_orange(torso):
    """Pixels of a red and of an orange shirt; both are redder than anything else.

    A pale orange shirt has a hue of 16 to 21, a red one 3 to 10 or above 165.
    Skin and shade beside a small red shirt look orange too, but are darker.
    """
    if not torso.size:
        return 0,0
    hue,full,bright = cv2.split(cv2.cvtColor(np.ascontiguousarray(torso),cv2.COLOR_RGB2HSV))
    shirt = (full>=60)&(bright>=42)
    return (int(np.count_nonzero(shirt&((hue<=10)|(hue>=165)))),
            int(np.count_nonzero(shirt&(bright>=170)&(hue>=13)&(hue<=23))))


def yellow_or_maroon(torso):
    """Pixels of a yellow shirt, and of dark cloth that is not turf.

    A small yellow shirt has a rim of brown where it melts into the grass, which
    passes for maroon. Only bright yellow counts: around a dark shirt the rim of
    the lighter turf is yellowish too.
    """
    if not torso.size:
        return 0,0
    r,g,b = cv2.split(torso.astype(np.int16))
    yellow = (r>=150)&(r>=g-10)&(np.minimum(r,g)-b>=50)
    return int(np.count_nonzero(yellow)),int(np.count_nonzero(~yellow&(g<=r+12)&(r<150)))


class OfficialFilter:
    """Exclude officials before jersey smoothing can assign them to a team."""
    def __init__(self):
        self.history = {}
        self.excluded = set()

    def observe(self,rgb,rows,identities,masks,teams,now,referee,assistants,view):
        self.excluded.clear()
        self.history = {k:v for k,v in self.history.items() if now-v[0]<=.65}
        if not masks or not (referee or assistants):
            return set()
        kits = {}
        light, dark = Counter(),Counter()
        for idx,(x,y,w,h,_) in enumerate(rows):
            left,right = max(0,round(x-.24*w)),round(x+.24*w)
            torso = np.s_[max(0,round(y-.29*h)):round(y-.03*h),left:right]
            shorts = rgb[round(y+.04*h):round(y+.23*h),left:right]
            if not shorts.size:
                continue
            votes = {c:cv2.countNonZero(m[torso]) for c,m in masks.items()}
            color = max(votes,key=votes.get)
            if votes[color]<max(4,.045*w*h):
                continue
            black = (shorts.max(axis=2)<78).mean()>=.45
            pale = (shorts.min(axis=2)>120).mean()>=.40
            if not black and not pale:
                # Coloured shorts count only with clear non-grass pixels.
                r,g,b = cv2.split(shorts.astype(np.int16))
                pale = ((np.maximum(r,b)>100)&(np.maximum(r,b)>g+20)).mean()>=.45
            light[color] += int(pale)
            dark[color] += int(black)
            kits[idx] = color,black,pale

        frequency = Counter(c for c,_,_ in kits.values())
        blocked = set()
        for idx,(x,y,w,h,_) in enumerate(rows):
            identity = identities.get(idx)
            color,black,pale = kits.get(idx,(None,False,False))
            edge = False
            if view:
                feet = y+.46*h
                pos = view.ground(view.column(52.5,feet),feet)
                edge = pos is None or min(pos[1],68-pos[1])<1.5
            enabled = assistants if edge else referee
            if not enabled:
                continue
            manual = bool(referee and referee==color)
            # Retain an official through a brief shirt-colour change. Never
            # renew the exclusion without fresh evidence of the official kit.
            if identity is not None and self.history.get(identity,(0,0,False))[2] and not pale:
                blocked.add(idx)
                self.excluded.add(identity)
                continue
            if not teams:
                # During discovery do not let a lone contrasting referee vote
                # as the second team. Keep groups in matching dark shorts.
                if color and (manual or (black and frequency[color]==1 and len(kits)>=5
                                          and max(frequency.values())>=3)):
                    blocked.add(idx)
                    if identity is not None:
                        self.excluded.add(identity)
                        self.history[identity] = now,1,True
                continue
            other = color is not None and color not in teams
            # Never reject a team colour by itself. Require a persistent
            # shorts mismatch against several teammates visible together.
            mismatch = len(set(teams))>1 and black and light[color]>=3 and dark[color]==1
            suspect = (other and (manual or black)) or (mismatch and (manual or referee=="Otomatis" or edge))
            _,count,locked = self.history.get(identity,(now,0,False))
            if suspect:
                count += 1
                locked = locked or (other and manual) or count>=(2 if edge or manual else 3)
                if identity is not None:
                    self.history[identity] = now,count,locked
            elif pale and color in teams:
                self.history.pop(identity,None)
                locked = False
            if locked or (other and suspect):
                blocked.add(idx)
                if identity is not None:
                    self.excluded.add(identity)
        return blocked


def striped_kit(patch,teams,previous=None):
    """Resolve red/navy stripes only against a known light opponent."""
    if not patch.size or set(teams or ()) not in ({"Merah","Putih"},{"Biru","Putih"},{"Gelap","Putih"}):
        return None
    target = next(t for t in teams if t!="Putih")
    r,g,b = cv2.split(patch.astype(np.int16))
    if (np.minimum(np.minimum(r,g),b)>140).mean()>.16:
        return None
    red = (r>=55)&(r>g+16)&(r>b+6)
    navy = (b>g+9)&(b>=r+3)&(b<155)
    purple = (r>g+9)&(b>g+10)&(np.maximum(r,b)<150)
    ink = navy|purple
    if (red|ink).mean()<.38:
        return None
    # Require mixed hues or a recently seen player before recovering a
    # blue-only back as red. A solid blue referee is not a striped player.
    if ink.mean()>=.15 and (red.mean()>=.09 or purple.mean()>=.22 or previous==target):
        return target
    return None


def dark_kit_votes(patch):
    """Navy and faded black in a detected torso, excluding turf and red shirts."""
    if not patch.size:
        return 0
    r,g,b = cv2.split(patch.astype(np.int16))
    peak = np.maximum(np.maximum(r,g),b)
    navy = (b>=r+9)&(b>=g+4)&(b<=135)
    charcoal = (peak<=85)&(peak-np.minimum(np.minimum(r,g),b)<=23)
    dark = (navy|charcoal)&(g<=b+6)&(r<=b+9)
    count = int(dark.sum())
    return count if count>=max(4,.34*dark.size) else 0


def dark_red_votes(patch,share=.5):
    """Maroon in a small or blurred torso, where it fades to brown.

    The lower part is left out: white shorts would outvote the shirt.
    share: how much of the shirt has to be maroon. From half on, the opponent
    may wear dark shirts; then a navy shirt with a red stripe is refused.
    """
    h = len(patch)
    r,g,b = cv2.split(patch[:max(2,round(.7*h))].astype(np.int16))
    cloth = (g<=r+12)|(g<=b+12)
    maroon = cloth&(r>=g)&(r>=b+10)&(r<150)
    count = int(maroon.sum())
    if count<max(4,share*cloth.sum(),.5*share*maroon.size):
        return 0
    if share>=.5:
        low = patch[round(.65*h):].astype(np.int16)
        navy = (low[...,2]>=low[...,0]+3)&(low[...,0]<115)&(low[...,1]<=low[...,2]+12)
        if navy.mean()>=.1 or b[cloth].sum()>=.76*r[cloth].sum():
            return 0
    return count


def blue_share(patch):
    r,g,b = cv2.split(patch.astype(np.int16))
    return float(((b>r+8)&(b>=g-2)&(b>95)).mean())


def is_goal_tint(foot,torso,shirt):
    if not foot or min(foot[0],105-foot[0])>9 or abs(foot[1]-34)>12:
        return False
    if keeper_tint(shirt):
        return True
    if not torso.size:
        return False
    r,g,b = cv2.split(torso.astype(np.int16))
    light = (r>=155)&(g>=155)
    yellow = light & (r-b>=23)&(g-b>=28)&(abs(g-r)<43)
    return bool(yellow.sum()>=max(4,.55*light.sum(),.10*g.size))


def keeper_tint(patch):
    """Detect a yellow/lime kit even when highlights pass the white mask."""
    if not patch.size:
        return False
    r,g,b = cv2.split(patch.astype(np.int16))
    bright = (g>=160)&(r>=125)
    tinted = bright & (g-b>=43)&(r-b>=30)&(abs(g-r)<60)
    return bool(tinted.sum()>=max(5,.50*bright.sum(),.13*g.size))


def is_lime(patch):
    """A lime shirt taken for white: clearly tinted, yet not green like the referee."""
    if not patch.size:
        return False
    r,g,b = (c.ravel() for c in cv2.split(patch.astype(np.int16)))
    lit = (g>=145)&(r>=110)
    if lit.sum()<max(4,.2*lit.size):
        return False
    return bool(np.median((g-b)[lit])>=50 and 24<=np.median((g-r)[lit])<=50
                and np.median((r-b)[lit])>=14)


class BodyTracker:
    def __init__(self):
        from supervision.tracker.byte_tracker.core import ByteTrack
        self.engine = session()
        self.device = "GPU" if "DmlExecutionProvider" in self.engine.get_providers() else "CPU"
        self.tile_index = 0
        self.last_tile = float("-inf")
        self.tile_count = 0
        self.tile_delay = .5
        self.striped = False    # one team wears blue and white stripes
        self.pale = [0,0]
        self.ahead = None
        with warnings.catch_warnings():
            # The version is pinned; the notice about a later one is not for users.
            warnings.simplefilter("ignore",FutureWarning)
            self.byte = ByteTrack(track_activation_threshold=.17, lost_track_buffer=18,
                                  minimum_matching_threshold=.91, frame_rate=10)
        self.reset()

    def reset(self):
        self.byte.reset()
        self.offset = np.zeros(2)
        self.generation = getattr(self,"generation",0)+1
        self.previous = None
        self.shift = None
        self.colors = {}
        self.officials = OfficialFilter()
        self.ids = {}
        self.sizes = {}
        self.keeper_ids = {}
        self.keeper = None
        self.people = []
        self.low = []           # whoever stands at the bottom, such as the taker of a corner behind the line
        self.ball = BallTracker()
        previous_pitch = getattr(self,"pitch",None)
        self.pitch = PitchMapper()
        if previous_pitch:
            self.pitch.profile = previous_pitch.profile
            self.pitch.wide = previous_pitch.profile=="16"
            self.pitch.track_until = previous_pitch.track_until

    def search_tile(self, source, rows, center, now):
        delay = .35 if center is not None and self.tile_delay==.5 else self.tile_delay
        if now-self.last_tile<delay:
            return ()
        if center is None:
            center = (320,160,480)[self.tile_index]
            self.tile_index = (self.tile_index+1)%3
        self.last_tile = now
        self.tile_count += 1
        try:
            # In the same line as the next picture: the chip takes one at a time.
            result = worker().submit(lambda:list(tile_candidates(source,self.engine,rows,center))).result()
            self.tile_delay = .5
            return result
        except Exception as error:
            # A failed optional inference must not disable the main player tracker.
            self.tile_delay = 5.
            print(f"Pencarian bola tambahan ditunda: {error}",flush=True)
            return ()

    def detect(self, rgb, now, teams, masks, source=None,referee="Otomatis",assistants=True):
        from supervision.detection.core import Detections
        started = time.perf_counter()
        self.other_kits = {}
        self.pale = [0,0]       # white shirts in this picture, and those with blue in them
        balls = []
        airborne = []
        self.lying,self.low = [],[]
        ahead = self.ahead if self.ahead is not None and self.ahead.source is source else None
        rows = people(rgb,self.engine,balls,airborne,self.lying,self.low,ahead)
        if rows is None:
            self.reset()
            return []
        # Reject spectators on the track using turf around the feet.
        red,green,blue = cv2.split(rgb)
        grass = (cv2.subtract(green,cv2.max(red,blue))>10)&(green>40)
        def on_pitch(row):
            x,y,w,h,_ = row
            u,v = round(x),round(y+.48*h)
            patch = grass[max(0,v-4):v+9,max(0,u-12):u+13]
            return bool(patch.size and patch.mean()>.38)
        rows = self.people = [row for row in rows if on_pitch(row)]
        gray = cv2.cvtColor(rgb[65:311,20:-20],cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Ignore fixed stream borders and emphasize moving pitch markings.
        gray -= cv2.GaussianBlur(gray,(21,21),4)
        marks = pitch_marks(gray,rows)
        if self.previous is not None:
            t,last,last_marks = self.previous
            self.shift = camera_shift(last,gray,last_marks,marks,self.shift) if now-t<=.55 else None
            if self.shift is None:
                self.reset()
            else:
                self.offset += self.shift
        self.previous = now,gray,marks
        check = ball_check.load()
        picture = source if source is not None else rgb
        checked = {}
        def confidence(x,y):
            if (x,y) not in checked:
                checked[x,y] = check(picture,x,y)
            return checked[x,y]

        def search(center):
            if time.perf_counter()-started>.12:
                return ()
            found = self.search_tile(picture,rows,center,now)
            return check.filter(picture,found,cache=checked) if check else found

        self.pitch.update(rgb,now,self.shift)
        self.keeper = goal_keeper(rgb,rows,self.pitch,now)
        self.pitch.align_projection(rgb)
        self.keeper_ids = {k:t for k,t in self.keeper_ids.items() if now-t<2.5}
        if check:
            balls = check.filter(picture,balls,[(x,y) for x,y,_ in airborne],cache=checked)
            if not any(score>=.85 for *_,score in balls):
                extra = check.at_feet(picture,rows) or check.sweep(picture,rows=rows,known=ahead.spots.result() if ahead and ahead.spots else None)
                # Both searches already require the stricter AT_FEET score.
                checked.update({(x,y):ball_check.AT_FEET for x,y,_ in extra})
                balls.extend(extra)
        self.ball.update(balls,now,self.shift,search if rows else None,rgb,rows,self.pitch.view,self.pitch.outline,
                         verify=(lambda x,y:confidence(x,y)>=ball_check.REJECT) if check else None,
                         sure=(lambda x,y:confidence(x,y)>=ball_check.SURE) if check else None,
                         local_search=(lambda point:check.near_track(picture,point)) if check else None)
        self.ball.airborne = airborne
        if self.last_tile==now and self.tile_delay!=5.:
            self.tile_delay = 1. if time.perf_counter()-started>.15 else .5
        # Stabilize the camera before associating small, fast-moving players.
        xyxy = []
        for x,y,w,h,_ in rows:
            x,y = np.array([x,y])-self.offset
            half = max(11,w*.75)
            xyxy.append([x-half,y-h*.6,x+half,y+h*.6])
        det = Detections(xyxy=np.asarray(xyxy,np.float32).reshape(-1,4),
                         confidence=np.array([r[4] for r in rows],np.float32),
                         class_id=np.zeros(len(rows),np.int32),
                         data={"idx":np.arange(len(rows))})
        tracked = self.byte.update_with_detections(det)
        identities = dict(zip(tracked.data.get("idx",[]),tracked.tracker_id)) if len(tracked) else {}
        excluded = self.officials.observe(rgb,rows,identities,masks,teams,now,referee,assistants,self.pitch.view)
        points = []
        self.ids, self.sizes = {}, {}
        self.colors = {k:v for k,v in self.colors.items() if now-v[1]<1}
        for idx,(x,y,w,h,score) in enumerate(rows):
            view = self.pitch.view
            if (view is not None and view.field_x in (16.5,88.5)
                    and view.ground(x,y+.46*h) is None):
                continue
            if idx in excluded:
                self.colors.pop(identities.get(idx),None)
                continue
            identity = identities.get(idx)
            if self.keeper and (x,y)==self.keeper[1:]:
                if identity is not None:
                    self.keeper_ids[identity] = now
                self.colors.pop(identity,None)
                continue
            if identity in self.keeper_ids:
                self.colors.pop(identity,None)
                continue
            if identity is None and score<.18 and not (teams and score>=.15 and y<145 and h<26):
                continue
            roi = np.s_[round(y-.29*h):round(y+.015*h),round(x-.27*w):round(x+.27*w)]
            votes = {name:cv2.countNonZero(mask[roi]) for name,mask in masks.items()}
            if set(teams or ())!={"Merah","Putih"} and is_pink(rgb[roi],masks,roi,votes):
                votes["Merah"] = max(votes["Merah"],votes["Putih"]+1)
            if "Merah" in votes and (not teams or "Merah" in teams) and rgb[roi].size:
                # Less will do once the opponent is known not to wear dark shirts.
                maroon = dark_red_votes(rgb[roi],.35 if teams and "Gelap" not in teams else .5)
                if maroon:
                    votes["Merah"] = max(maroon,1+max(votes.values()))
            # Combine evidence only for known dark kits. Keep blue opponents distinct.
            # Slate grey fits no mask at all, so before the teams are known it
            # counts as dark too, unless the shirt shows another colour.
            if "Gelap" in masks and (not teams or "Gelap" in teams and "Biru" not in teams):
                dark = dark_kit_votes(rgb[roi])
                if dark and not any(votes.get(name,0)>=.55*dark for name in teams or votes if name!="Gelap"):
                    votes["Gelap"] = max(votes["Gelap"],dark+1)
            # Tiny shirts often lose saturation after downscaling. Consult the
            # original torso patch, never infer team solely from the shorts.
            if h<29 and source is not None and teams and votes:
                sy,sx = source.shape[0]/360, source.shape[1]/640
                patch = source[round((y-.31*h)*sy):round((y+.04*h)*sy),
                               round((x-.31*w)*sx):round((x+.31*w)*sx)]
                if patch.size:
                    r,g,b = cv2.split(patch.astype(np.int16))
                    if "Gelap" in teams and "Biru" not in teams and "Gelap" in votes:
                        evidence = dark_kit_votes(patch)
                        if evidence and not any(votes.get(team,0)>=.3*rgb[roi].shape[0]*rgb[roi].shape[1]
                                                for team in teams if team!="Gelap"):
                            votes["Gelap"] = max(votes["Gelap"],int(evidence/(sx*sy))+1)
                    if "Putih" in teams and "Putih" in votes:
                        pale = np.minimum(np.minimum(r,g),b)
                        bright = np.count_nonzero((pale>145)&(np.maximum(np.maximum(r,g),b)-pale<48))
                        if bright>=max(5,.24*r.size):
                            votes["Putih"] = max(votes["Putih"],round(bright/(sx*sy)))
                    for name,primary,other in (("Merah",r,np.maximum(g,b)),("Biru",b,np.maximum(g,r))):
                        if name not in teams or name not in votes:
                            continue
                        evidence = np.count_nonzero((primary-other>=14)&(primary>=40))
                        if evidence>=max(4,.14*r.size):
                            votes[name] = max(votes[name],int(evidence*1.25/(sx*sy)))
            if set(teams or ())=={"Merah","Oranye"} and votes:
                # The rules for small and shaded red shirts above also take orange ones.
                red,orange = red_or_orange(rgb[roi])
                if red+orange>=4:
                    name = "Oranye" if orange>3*red else "Merah"
                    votes[name] = max(votes["Merah"],votes["Oranye"])+1
            if {"Merah","Kuning"}==set(teams or ()) and votes:
                yellow,maroon = yellow_or_maroon(rgb[roi])
                if yellow>maroon and yellow>=max(4,.12*rgb[roi].shape[0]*rgb[roi].shape[1]):
                    # Two players in one box keep their earlier colour; a rim alone does not count.
                    votes["Kuning"],votes["Merah"] = max(votes.values())+1,maroon if yellow<1.4*maroon else 0
            # Pale stripes often win the white mask even on a blue jersey.
            # Only resolve that ambiguity once a white opponent has been ruled out.
            if teams and "Biru" in teams and "Biru" in votes and "Putih" not in teams and votes.get("Putih",0)>=4:
                if rgb[roi].size and blue_share(rgb[roi])>=(.04 if self.striped else .14):
                    votes["Biru"] = max(votes["Biru"],votes["Putih"]+1)
            if not votes:
                continue
            color = max(votes,key=votes.get)
            if votes[color]<max(3,.019*w*h):
                color = None
            if color=="Putih" and not self.striped:
                self.pale[0] += 1
                self.pale[1] += blue_share(rgb[roi])>=.14
            if self.striped and color=="Biru" and color not in (teams or (color,)) and "Putih" in teams:
                color = "Putih"
            if teams and "Putih" in teams and (color not in teams or (color=="Putih" and votes["Putih"]<.06*w*h)):
                old,stamp = self.colors.get(identity,(None,now))
                torso = rgb[roi]
                if source is not None:
                    sy,sx = source.shape[0]/360,source.shape[1]/640
                    torso = source[round((y-.31*h)*sy):round((y+.015*h)*sy),
                                   max(0,round((x-.3*w)*sx)):round((x+.3*w)*sx)]
                resolved = striped_kit(torso,teams,old if now-stamp<=.45 else None)
                if resolved in votes:
                    color = resolved
            if (color=="Biru" and set(teams)=={"Gelap","Putih"} and y>60):
                # A blue back with light shorts can be the same striped kit.
                shorts = rgb[round(y+.04*h):round(y+.29*h),round(x-.30*w):round(x+.30*w)]
                if shorts.size and (shorts.min(axis=2)>125).mean()>.18:
                    color = "Putih"
            # Lime keeper shirts can pass the white mask on compressed video.
            outline = self.pitch.outline
            keeper_map = outline or (self.pitch.view if self.pitch.seen is not None and now-self.pitch.seen<=.35 else None)
            if (keeper_map and self.pitch.wide and teams and "Putih" in teams
                    and not set(teams).intersection(("Hijau","Kuning"))):
                foot = keeper_map.ground(x,y+.46*h)
                torso = rgb[max(0,round(y-.32*h)):round(y+.12*h),
                            max(0,round(x-.32*w)):round(x+.32*w)]
                if is_goal_tint(foot,torso,rgb[roi]):
                    if identity is not None:
                        self.keeper_ids[identity] = now
                    self.colors.pop(identity,None)
                    continue
            # A keeper who leaves his line is still no team-mate of the attackers.
            if color=="Putih" and keeper_map and teams and not set(teams).intersection(("Hijau","Kuning")):
                foot = keeper_map.ground(x,y+.46*h)
                if (foot and min(foot[0],105-foot[0])<=16.5 and abs(foot[1]-34)<=20.2
                        and is_lime(rgb[roi])):
                    self.colors.pop(identity,None)
                    continue
            if color=="Putih" and outline and teams and "Hijau" not in teams:
                foot = outline.ground(x,y+.46*h)
                if foot and min(foot[0],105-foot[0])<5.5:
                    r,g,b = cv2.split(rgb[roi].astype(np.int16))
                    bright = g>170
                    if bright.sum()>=5 and np.median((g-r)[bright])>25 and np.median((g-b)[bright])>45:
                        self.colors.pop(identity,None)
                        continue
            if identity in self.colors:
                old,seen = self.colors[identity]
                # A shadow can turn blue into dark pixels. Require a recent
                # matching track and supporting kit pixels, not shorts alone.
                if (old=="Biru" and color=="Gelap" and old in teams and "Gelap" not in teams
                        and now-seen<=.55 and votes[old]>=1):
                    shorts = masks[old][round(y+.04*h):round(y+.29*h),
                                        round(x-.30*w):round(x+.30*w)]
                    if shorts.size and cv2.countNonZero(shorts)>=.12*shorts.size:
                        color = old
                if (old=="Gelap" and old in teams and now-seen<=.60
                        and color not in teams and votes.get(old,0)>=2
                        and color in (None,"Biru") and "Biru" not in teams):
                    color = old
                if (color is None and now-seen<=.32) or (color and votes[old] >= .5*votes[color]):
                    color = old
            if identity is None and score<.18 and (color not in teams or votes[color]<max(4,.05*w*h)):
                continue
            if color and teams and color not in teams:
                self.other_kits[color] = self.other_kits.get(color,0)+1
            if not color or (teams and color not in teams):
                continue
            if identity is not None:
                if votes[color]>=max(3,.019*w*h):
                    self.colors[identity] = (color,now)
                self.ids[(x,y)] = identity
            self.sizes[(x,y)] = (w,h)
            points.append((color,x,y))
        return points
