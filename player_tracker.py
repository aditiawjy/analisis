"""Short tracks on the visible part of a football pitch, normalized to 640x360."""
from collections import Counter, deque
from shared_kit import SharedKit
from math import hypot
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time
from pitch_mapper import along, penalty_depth, PenaltyOutline
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np


@dataclass
class Movement:
    counts: tuple
    forward: tuple
    back: tuple
    chase: tuple
    gap: float
    matches: int
    valid: bool

    def collective_motion(self, side):
        """Normalised forward support and defensive recovery for one wave."""
        opponent = 1-side
        support = min(1.,self.forward[side]/3)
        recovery = min(1.,(self.back[opponent]+self.chase[opponent])/4)
        return support,recovery

    def attacking_side(self):
        for i in range(2):
            if (self.forward[i] >= 2 and self.forward[i] > self.back[i]
                    and self.forward[i] > self.forward[1-i] and self.back[1-i]):
                return i
        return None


def shirt_masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    grass = cv2.inRange(hsv, (24, 63, 30), (87, 255, 255))
    if cv2.countNonZero(grass) < 0.52 * grass.size:
        return {}
    inside = cv2.blur(grass, (37, 37)) > 145
    inside[:42] = False
    inside[317:] = False
    # Exclude long pitch markings before looking for small jersey patches.
    white = cv2.inRange(hsv, (0, 0, 150), (180, 80, 255))
    masks = {
        "Merah": cv2.inRange(hsv, (0, 60, 42), (10, 255, 255))
                 | cv2.inRange(hsv, (165, 60, 42), (180, 255, 255)),
        "Hijau": cv2.inRange(hsv,(68, 65, 42),(95, 255, 205)),
        "Oranye": cv2.inRange(hsv,(11, 85, 155),(23, 255, 255)),
        "Putih": white,
        "Biru": cv2.inRange(hsv, (96, 65, 48), (136, 255, 255)),
        "Kuning": cv2.inRange(hsv, (19, 75, 176), (37, 255, 255)),
        "Gelap": cv2.inRange(hsv, (0, 0, 0), (180, 255, 55)),
    }
    r,g,b = cv2.split(rgb)
    masks["Merah"] |= cv2.inRange(cv2.subtract(r,cv2.max(g,b)), 24, 255) & cv2.inRange(r, 42, 157)
    for mask in masks.values():
        mask[~inside] = 0
    return masks


def shirts(rgb):
    found = []
    for name, mask in shirt_masks(rgb).items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 3) if name=="Putih" else (2, 2), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:]):
            if (name!="Putih" or (area>=26 and h>=7)) and 2 <= w <= 22 and 4 <= h <= 31 and 9 <= area <= 270 and w <= 1.65*h:
                if not any(abs(x-a)<8 and abs(y-b)<13 for _, a, b in found):
                    found.append((name, float(x), float(y)))
    return found


def pair_tracks(old, new, shift, dt):
    """The same players in two pictures: (x, y, pixels per second)."""
    return [(*new[j], vx) for _, j, vx in nearest_pairs(old, new, shift, dt)]


def nearest_pairs(old, new, shift, dt):
    """Unique nearest neighbours with a speed gate after removing pan: (old, new, speed)."""
    dx, dy = shift
    pairs = []
    for i, (x, y) in enumerate(old):
        for j, (a, b) in enumerate(new):
            u, v = a-x-dx, b-y-dy
            distance = np.hypot(u, v)
            if distance <= min(40, 110*dt+5):
                pairs.append((distance, i, j, u/dt))
    used_old, used_new, links = set(), set(), []
    for _, i, j, vx in sorted(pairs):
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            links.append((i, j, vx))
    return links


@dataclass
class Marker:
    x: float
    y: float
    seen: float
    speed: float | None = None
    size: tuple = (14,24)
    identity: int | None = None


class MarkerTracker:
    """Visual continuity only. Never feed inferred positions into match statistics."""
    def __init__(self):
        self.gray = None
        self.boxes = [[], []]
        self.sample = None
        self.last = None

    def update(self, rgb, now, tracker, sample):
        frame = cv2.resize(rgb, (640,360), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        old, self.gray = self.gray, gray
        last, self.last = self.last, now
        fresh = sample is not None and sample != self.sample
        self.sample = sample
        grass = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV), (24,63,30), (87,255,255))
        if cv2.countNonZero(grass) < (.47 if any(self.boxes) else .52) * grass.size:
            self.boxes = [[], []]
            self.gray = None
            return self.boxes
        if old is None or now-last > .5:
            self.boxes = [[], []]
        else:
            self._follow(old, gray, now)
        if fresh:
            officials = getattr(tracker.body,"officials",None)
            if officials and officials.excluded:
                self.boxes = [[m for m in group if m.identity not in officials.excluded]
                              for group in self.boxes]
            for i, group in enumerate(tracker.visible):
                motion = {(x,y):v for x,y,v in tracker.tracks[i]} if tracker.tracks else {}
                # Retain the measurement timestamp across preview-only frames.
                self._correct(i, group, motion, sample, tracker.body)
        if tracker.body and any(self.boxes):
            # Do not carry a lost track across empty grass during a fast pan.
            for i,team in enumerate(self.boxes):
                self.boxes[i] = [m for m in team if (fresh and m.seen == sample) or
                                 self._has_foreground(grass, m)]
        return self.boxes

    @staticmethod
    def _has_foreground(grass, marker):
        x, y = round(marker.x), round(marker.y)
        w = max(3, round(marker.size[0]*.32))
        h = max(5, round(marker.size[1]*.31))
        region = grass[max(0,y-h):y+h,max(0,x-w):x+w]
        return region.size > 0 and cv2.countNonZero(region) < .88*region.size

    def _follow(self, old, gray, now):
        # Optical flow includes the camera pan. Check the reverse path for drift.
        items = [(i,m) for i,team in enumerate(self.boxes) for m in team if now-m.seen<=.5]
        self.boxes = [[], []]
        if not items:
            return
        src = np.float32([[m.x,m.y] for _,m in items])
        opts = dict(winSize=(19,19), maxLevel=3)
        dst, ok, err = cv2.calcOpticalFlowPyrLK(old,gray,src,None,**opts)
        rev, back, _ = cv2.calcOpticalFlowPyrLK(gray,old,dst,None,**opts)
        good = (ok.ravel()>0) & (back.ravel()>0) & (err.ravel()<24)
        good &= np.linalg.norm(rev-src,axis=1)<2.5
        good &= np.linalg.norm(dst-src,axis=1)<110
        if not good.any():
            return
        delta = np.median((dst-src)[good],axis=0)
        # Drop the previous scene when the pitch changes and most tracks fail.
        change = cv2.absdiff(gray[60:310:4,::4],old[60:310:4,::4])
        if (good.mean()<.35 and change.mean()>12) or change.mean()>45:
            return
        for j,(i,m) in enumerate(items):
            if not good[j] and (good.sum()<3 or now-m.seen>.32):
                continue
            x,y = dst[j] if good[j] else src[j]+delta
            if 3<x<637 and 36<y<324:
                self.boxes[i].append(Marker(float(x),float(y),m.seen,m.speed,m.size,m.identity))

    def _correct(self, i, group, motion, now, body):
        # Reacquire each jersey independently and keep one box per player.
        remaining = list(self.boxes[i])
        corrected = []
        # Reserve ID matches first so a crossing teammate cannot steal a box.
        ids = body.ids if body else {}
        reserved = {ids[xy] for xy in group if xy in ids}
        for x,y in group:
            identity = ids.get((x,y))
            nearest = next((m for m in remaining if identity is not None and m.identity==identity),None)
            if nearest is None:
                candidates = (m for m in remaining if m.identity not in reserved)
                nearest = min(candidates,key=lambda m:(m.x-x)**2+(m.y-y)**2,default=None)
            elif np.hypot(nearest.x-x,nearest.y-y)>=15:
                remaining.remove(nearest)
                nearest = None
            size = body.sizes.get((x,y),(14,24)) if body else (14,24)
            speed = motion.get((x,y))
            if nearest and np.hypot(nearest.x-x,nearest.y-y)<15:
                remaining.remove(nearest)
                x,y = .6*x+.4*nearest.x, .6*y+.4*nearest.y
                size = tuple(.4*a+.6*b for a,b in zip(size,nearest.size))
            corrected.append(Marker(x,y,now,speed,size,identity))
        for m in remaining:
            if body and now-m.seen>.45:
                continue
            # Keep separate IDs shoulder to shoulder, but suppress overlapping
            # duplicates after an ID switch. Only the preview uses these boxes.
            def distinct(n):
                known = m.identity is not None and n.identity is not None and m.identity!=n.identity
                separation = max(8,.65*min(m.size[0],n.size[0])) if known else (19 if body else 14)
                return np.hypot(m.x-n.x,m.y-n.y)>separation
            if all(distinct(n) for n in corrected):
                corrected.append(m)
        self.boxes[i] = corrected[:13]


BLOCK = 5.          # seconds of play that count as one piece of evidence for a half
HELD = 4            # pieces before they can hold a direction
MIXED = 6           # pieces after which contradicting ones mean doubt
SURE = 2.5          # how many standard errors the mean gap must be from zero


class AttackDirection:
    """Where the teams stand decides; the goalkeeper only helps until then.

    The side defending the left goal stands further left on average. One view
    can mislead, but over half a minute of play this holds steadily.
    """
    def __init__(self):
        self.spread = deque()   # time, seconds, mean image x of each colour
        self.settled = False
        self.history = []
        self.confirmed = False
        self.manual = False
        self.conflict = False
        # Sides only change at half time, so separate scenes must agree.
        self.trust = self.contrary = 0
        self.scene = None
        self.counted = self.called = float("-inf")
        self.half = None        # 1 or 2 by the match clock, None around half time or unknown
        self.resumed = float("-inf")    # end of the last long interruption
        self.checked = float("-inf")    # when the clock last confirmed the half
        self.whole = []         # pieces of this half: seconds, and the gap summed over them

    HALVES = ((60,44*60,1),(52*60,95*60,2))     # added time belongs to neither

    def clock(self,seconds,seen):
        """The match clock as read at `seen`: sides cannot change within a half."""
        if seen<=self.checked:
            return
        half = next((half for start,end,half in self.HALVES if start<=seconds<=end),None)
        self.checked = seen
        if half and half!=self.half:
            self.whole = []
        self.half = half

    def note_half(self,now,teams):
        """Add the latest picture to the evidence of the whole half."""
        if self.half and self.checked>=self.resumed and self.spread and self.spread[-1][0]==now:
            _,dt,means = self.spread[-1]
            if all(team in means for team in teams):
                if not self.whole or self.whole[-1][0]>=BLOCK:
                    self.whole.append([0.,0.])
                self.whole[-1][0] += dt
                self.whole[-1][1] += dt*(means[teams[1]]-means[teams[0]])

    def half_says(self):
        """1 or -1 as all of this half shows, 0 if it contradicts itself, None if unknown.

        Similar shirts mix up the teams: then the gap changes sign all the time
        and half a minute of it proves nothing.
        """
        gaps = [total/seconds for seconds,total in self.whole if seconds>=BLOCK]
        if not self.half or self.checked<self.resumed or len(gaps)<HELD:
            return None
        mean = sum(gaps)/len(gaps)
        error = max(10.,float(np.std(gaps,ddof=1)))/len(gaps)**.5
        if abs(mean)>=SURE*error:
            return 1 if mean>0 else -1
        return 0 if len(gaps)>=MIXED else None

    def note_positions(self,now,points):
        groups = {}
        for color,x,_ in points:
            groups.setdefault(color,[]).append(x)
        means = {c:sum(xs)/len(xs) for c,xs in groups.items() if 3<=len(xs)<=11}
        last = self.spread[-1][0] if self.spread else now
        if now-last>20:
            # A long interruption may have been half time: decide afresh.
            self.spread.clear()
            self.settled = False
            self.resumed = now
        if len(means)>=2:
            self.spread.append((now,min(.35,now-last),means))
        while sum(r[1] for r in self.spread)>30:
            self.spread.popleft()

    def positions(self,teams):
        """Direction of the first team, seconds observed, and mean gap in pixels."""
        rows = [(dt,means[teams[1]]-means[teams[0]]) for _,dt,means in self.spread
                if all(team in means for team in teams)]
        seconds = sum(dt for dt,_ in rows)
        gap = sum(dt*d for dt,d in rows)/seconds if seconds else 0.
        return (1 if gap>0 else -1),seconds,abs(gap)

    def settle(self,teams,current):
        """Decide from positions. None leaves the decision to the goalkeeper."""
        half = self.half_says()
        if half==0:
            self.conflict = True
            return current
        if half:
            if half!=current:
                self.scene = None
            self.trust,self.contrary = max(1,self.trust),0
            self.settled = self.confirmed = True
            self.conflict = False
            return half
        target,seconds,gap = self.positions(teams)
        if seconds>=12 and gap>=18:
            if target!=current and self.settled and not (seconds>=24 and gap>=25):
                # Perhaps a new half. Name no team until this is certain.
                self.conflict = True
                return current
            if target!=current:
                self.scene = None
            # One mistaken goalkeeper scene must not undo this later.
            self.trust,self.contrary = max(1,self.trust),0
            self.settled = self.confirmed = True
            self.conflict = False
            return target
        if self.settled:
            self.conflict = False
            return current

    def observe(self, now, keeper, points, teams, current):
        if self.manual:
            self.conflict = False
            return current
        self.note_positions(now,points)
        if now-self.called>12:
            # A long interruption may have been half time.
            self.trust = min(1,self.trust)
        self.called = now
        self.history = [r for r in self.history if 0<=now-r[0]<=8.]
        if keeper:
            side,kx,ky = keeper
            # Median depth resists a single offside runner or a lone high defender.
            depth = {}
            for color,x,y in points:
                distance = side*(kx-x)
                if 50<distance<560 and abs(y-ky)<130:
                    depth.setdefault(color,[]).append(distance)
            medians = {c:float(np.median(xs)) for c,xs in depth.items() if len(xs)>=2}
            # Two deepest defenders should agree with the median. A single
            # forward beyond the defensive line must not determine the side.
            if teams and all(c in medians for c in teams):
                a,b = teams
                near = {c:sorted(depth[c])[1] for c in teams}
                if (near[a]-near[b])*(medians[a]-medians[b])<=0:
                    medians.clear()
            # In a crowded box one team may have just one visible forward.
            # Require a clear defensive line in front of the keeper.
            if teams and all(c in depth for c in teams):
                near_counts = [sum(d<320 for d in depth[c]) for c in teams]
                i = int(near_counts[1]>near_counts[0])
                if (near_counts[i]>=3 and near_counts[i]-near_counts[1-i]>=2
                        and sorted(depth[teams[i]])[1]+35<np.median(depth[teams[1-i]])):
                    medians = {c:float(np.median(depth[c])) for c in teams}
                    medians[teams[i]] = sorted(depth[teams[i]])[1]
            if len(medians)>=2:
                self.history.append((now,side,medians))
        if not teams:
            return current
        self.note_half(now,teams)
        settled = self.settle(teams,current)
        if settled is not None:
            return settled
        for t,side,medians in self.history:
            if t<=self.counted or not all(team in medians for team in teams):
                continue
            a,b = (medians[team] for team in teams)
            if min(a,b)>350 or abs(a-b)<42:
                continue
            self.counted = t
            current = self.add(t,side,-side if a<b else side,current)
        self.conflict = self.contrary>=max(1,self.trust)
        target,seconds,gap = self.positions(teams)
        if seconds>=3 and gap>=18 and target!=current:
            # The goalkeeper scene disagrees with where the teams stand.
            self.conflict = True
        return current

    def add(self,t,side,target,current):
        """One vote. A whole scene counts once, however long it lasts."""
        if self.scene is None or t-self.scene["last"]>4 or side!=self.scene["side"]:
            self.scene = dict(side=side,votes=[],done=False)
        votes = self.scene["votes"]
        votes.append((t,target))
        del votes[:-40]
        self.scene["last"] = t
        same = [at for at,vote in votes if vote==target]
        if not self.confirmed and len(same)>=2 and len(same)>=.75*len(votes) and same[-1]-same[0]>=.14:
            # A first impression; the next clear scene may still correct it.
            self.confirmed,current = True,target
        if self.scene["done"] or len(same)<3 or len(same)<.75*len(votes) or same[-1]-same[0]<.75:
            return current
        self.scene["done"] = True
        if target==current:
            self.trust = min(2,self.trust+1)
            self.contrary = max(0,self.contrary-1)
        else:
            self.contrary += 1
            if self.contrary>self.trust:
                self.trust,self.contrary = 1,0
                return target
        return current

    def new_half(self):
        """Teams change ends: one clear scene is enough to turn the direction."""
        self.spread.clear()
        self.settled = False
        self.trust = self.contrary = 0
        self.scene = None
        self.half,self.whole = None,[]


def formation_shift(previous,current,dt):
    """Median forward speed of the same visible players in pitch coordinates."""
    if not .05<=dt<=.55:
        return None
    speeds = [[],[]]
    for key,x in current.items():
        if key in previous:
            speed = (x-previous[key])/dt
            if abs(speed)<=12:
                speeds[key[0]].append(speed)
    if min(map(len,speeds))<2 or sum(map(len,speeds))<5:
        return None
    return tuple(median(group) for group in speeds)


YOLO_LOG = Path(__file__).with_name("rekaman") / "yolo.log"


def tracking_log(message,error=False):
    # A read-only log directory must not interrupt live playback.
    try:
        logger = logging.getLogger("saba.yolo")
        if not logger.handlers:
            YOLO_LOG.parent.mkdir(exist_ok=True)
            handler = RotatingFileHandler(YOLO_LOG,maxBytes=1_000_000,backupCount=3,encoding="utf8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = False
        logger.log(logging.ERROR if error else logging.INFO,message,exc_info=error)
    except OSError:
        logging.getLogger(__name__).warning(message,exc_info=error)


class Recovery:
    def __init__(self):
        self.enabled = False
        self.profile = "Auto"
        self.failures = 0
        self.recovered = 0
        self.frames = deque(maxlen=18)
        self.retry_at = 0.


HOPELESS = 6        # failures in a row, over a minute, after which the players are not expected back
PATIENCE = 15.      # longest wait, in seconds, for a third colour to fade
NAVY = "Biru+Gelap"     # frames with one full group of blue and dark shirts together


class PlayerTracker:
    def __init__(self):
        self.body = None
        self.ahead = None       # what was already started for the picture to be observed now
        self.recovery = Recovery()
        self.referee = "Otomatis"
        self.assistants = True
        self.prev_ids = {}
        self.velocity = {}
        self.votes = Counter()
        self.shared_kit = SharedKit()
        self.group_frames = Counter()
        self.polls = 0      # frames that counted towards the choice of teams
        self.pale = [0,0]   # white shirts so far, and those with blue in them
        self.backs = deque(maxlen=160)      # the same per picture after the lock
        self.teams = ()
        self.previous = None
        self.tracks = ()        # per team (x, y, metres per second to the right or None)
        self.screen_speeds = [] # the same players in pixels per second, for the tempo
        self.strides = Strides()
        self.visible = ()
        self.markers = MarkerTracker()
        self.direction = 1
        self.orientation = AttackDirection()
        self.positions = Counter()
        self.frames = Counter()
        self.candidate = ()
        self.confirmations = 0
        self.voting = None
        self.locked_at = None
        self.lines_seen = None
        self.kits = deque()
        self.mismatch = ()
        self.detected = 0
        self.ground_tracks = {}

    @property
    def offline(self):
        return self.recovery.enabled and self.body is None

    def clear_motion(self):
        self.previous = None
        self.prev_ids = {}
        self.velocity.clear()
        self.ground_tracks.clear()
        self.markers = MarkerTracker()
        self.orientation.history.clear()
        self.visible = self.tracks = ()
        self.screen_speeds = []
        self.detected = 0
        self.kits.clear()

    def failed(self,now,stage):
        state = self.recovery
        state.enabled = True
        state.frames.clear()
        state.failures += 1
        delay = min(30,2**min(5,state.failures))
        state.retry_at = now+delay
        self.body = None
        self.clear_motion()
        tracking_log(f"YOLO {stage} gagal ({state.failures}), coba lagi dalam {delay} detik",True)

    def start_body(self,now=None):
        state = self.recovery
        state.enabled = True
        try:
            from vision_yolo import BodyTracker, session
            if state.failures:
                session.cache_clear()
            detector = BodyTracker()
            detector.pitch.profile = state.profile
            detector.pitch.wide = state.profile=="16"
            self.clear_motion()
            self.body = detector
        except Exception:
            self.failed(time.monotonic() if now is None else now,"inisialisasi")

    def prepare(self,rgb):
        """Start on a picture that will be observed after the one in hand."""
        if self.body:
            from vision_yolo import Ahead
            return Ahead(np.ascontiguousarray(rgb),self.body.engine)

    def reset_body(self,now=None):
        if self.body:
            try:
                self.body.reset()
            except Exception:
                self.failed(time.monotonic() if now is None else now,"reset")

    def formation(self,players,identities,dt):
        current = {}
        previous,projected = {},{}
        dx,dy = self.body.shift if self.body.shift is not None else (0.,0.)
        for i,x,y,(u,_) in players:
            identity = identities.get((x,y))
            if identity is not None:
                key = i,identity
                current[key] = (x,y)
                if key in self.ground_tracks:
                    a,b = self.ground_tracks[key]
                    old = self.body.pitch.view.ground(a+dx,b+dy)
                    if old:
                        sign = self.direction*(1 if i==0 else -1)
                        previous[key],projected[key] = old[0]*sign,u*sign
        self.ground_tracks = current
        return formation_shift(previous,projected,dt)

    def feet(self):
        if not self.body:
            return []
        return [(i,x,y+.46*self.body.sizes[(x,y)][1])
                for i,group in enumerate(self.visible) for x,y in group
                if (x,y) in self.body.sizes]

    def on_field(self,now):
        """Lock only after some seconds of play with pitch lines in view."""
        if not self.body:
            return True
        return now-self.voting[0]>=6 and self.lines_seen is not None and self.lines_seen>=self.voting[0]

    def check_kits(self,counts,now):
        """Notice locked colours that do not belong to this match.

        One locked team must be almost absent while another colour keeps
        appearing in numbers. A few odd shirts never satisfy this.
        """
        others = getattr(self.body,"other_kits",None)
        if not isinstance(others,dict) or self.orientation.manual:
            self.kits.clear()
            return
        if sum(counts.values())+sum(others.values())<5:
            return
        self.kits.append((now,{c for c in self.teams if counts[c]>=2},{c for c,n in others.items() if n>=3},
                          max(others,key=others.get) if sum(others.values())>=4 else None))
        while now-self.kits[0][0]>25:
            self.kits.popleft()
        total = len(self.kits)
        if total<60 or now-self.kits[0][0]<12:
            return
        absent = [c for c in self.teams if sum(c in seen for _,seen,*_ in self.kits)<.1*total]
        rivals = Counter(c for _,_,odd,_ in self.kits for c in odd)
        if absent and rivals and rivals.most_common(1)[0][1]>=.6*total:
            self.mismatch = absent[0],rivals.most_common(1)[0][0]
        elif absent and now-self.kits[0][0]>=20:
            # In poor light one shirt is read as two or three colours in turn.
            mixed = Counter(main for *_,main in self.kits if main)
            if sum(mixed.values())>=.6*total:
                self.mismatch = absent[0],mixed.most_common(1)[0][0]

    def join_navy(self,eligible,counts):
        """Count navy shirts as one team; the light makes them look blue or dark.

        Only when a third colour is stronger than one of the two, so a blue team
        against a dark team stays two teams. Changes `eligible`; returns the
        players in this frame and the frames with a full group, per colour.
        """
        seen,frames = Counter(counts),Counter(self.group_frames)
        if "Biru" not in eligible or "Gelap" not in eligible:
            return seen,frames
        other = max((n for k,n in eligible.items() if k not in ("Biru","Gelap") and "/" not in k),default=0)
        if other<=min(eligible["Biru"],eligible["Gelap"]):
            return seen,frames
        keep,drop = ("Gelap","Biru") if eligible["Gelap"]/.38>=eligible["Biru"] else ("Biru","Gelap")
        eligible[keep] += eligible.pop(drop)
        seen[keep] += seen.pop(drop,0)
        frames[keep] = max(frames[keep],frames[NAVY])
        return seen,frames

    def join_stripes(self,eligible,seen,frames):
        """Count a blue and white striped shirt as one blue team.

        Its front looks white and its back blue. Only when a third colour fields
        a team as well, so a blue team against a white team stays two teams.
        """
        third = max((n for k,n in frames.items() if k in eligible and k not in ("Biru","Putih") and "/" not in k),default=0)
        if ("Biru" not in eligible or "Putih" not in eligible or frames["Biru"]<.2*self.polls
                or third<.4*self.polls or self.pale[1]<.55*self.pale[0]):
            return False
        eligible["Biru"] += eligible.pop("Putih")
        seen["Biru"] += seen.pop("Putih",0)
        frames["Biru"] = max(frames["Biru"],frames["Putih"])
        return True

    def notice_stripes(self):
        """The same shirt when the teams were locked on its white front.

        Two blue backs at once are no referee. Dark shirts also look blue at
        times, so a dark opponent leaves the question open.
        """
        body,others = self.body,getattr(self.body,"other_kits",None)
        if (not isinstance(others,dict) or getattr(body,"striped",None) is not False or "Putih" not in self.teams
                or {"Biru","Gelap"}.intersection(self.teams)):
            return
        self.backs.append((others.get("Biru",0)>=2,*body.pale))
        polls,blue,white,mixed = len(self.backs),*map(sum,zip(*self.backs))
        if polls>=40 and blue>=.2*polls and mixed>=.5*white:
            body.striped = True
            print("Baju bergaris biru-putih dihitung satu tim (Putih).",flush=True)

    def observe(self, rgb, now):
        # A mirrored view of a screenshot is copied whole by every OpenCV call.
        source = rgb = np.ascontiguousarray(rgb)
        ahead,self.ahead = self.ahead,None
        if ahead is not None and ahead.source is not source:
            ahead = None        # that picture was skipped
        if self.body:
            self.body.ahead = ahead
        rgb = ahead.rgb if ahead else cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        if self.offline and now>=self.recovery.retry_at:
            self.start_body(now)
        if self.body:
            try:
                generation = self.body.generation
                shirts_only = tuple(t.split("/")[0] for t in self.teams)
                points = self.body.detect(rgb,now,shirts_only,shirt_masks(rgb),source,
                                          self.referee,self.assistants)
                points = self.shared_kit.separate(points,self.body,source,self.teams,now)
                if generation != self.body.generation:
                    self.velocity.clear()
                    self.previous = None
                    self.markers = MarkerTracker()
            except Exception:
                self.failed(now,"deteksi")
            else:
                self.recovery.frames.append(now)
                if self.recovery.failures:
                    self.recovery.recovered += 1
                    tracking_log(f"YOLO pulih setelah {self.recovery.failures} kegagalan")
                    self.recovery.failures = 0
                    self.recovery.retry_at = 0.
        if not self.body:
            points = shirts(rgb)
        else:
            previous_ids, self.prev_ids = self.prev_ids, self.body.ids
        counts = Counter(p[0] for p in points)
        self.detected = len(points)
        if self.teams:
            self.check_kits(counts,now)
            self.notice_stripes()
        # Bare patches of colour name the wrong teams, so wait while the detector is away for a moment.
        away = self.offline and self.recovery.failures<HOPELESS
        if not self.teams and len(points)>=5 and not away:
            # Forget colours from before a long interruption, such as a menu.
            if self.voting is None or now-self.voting[1]>10:
                self.voting = now,now
                self.votes.clear()
                self.positions.clear()
                self.frames.clear()
                self.group_frames.clear()
                self.polls = 0
                self.pale = [0,0]
                self.confirmations = 0
            self.voting = self.voting[0],now
            self.polls += 1
            pitch = getattr(self.body,"pitch",None)
            if pitch and (pitch.view is not None or pitch.outline is not None):
                self.lines_seen = now
            for k,n in counts.items():
                if 3<=n<=11:
                    self.group_frames[k] += 1
                if 2<=n<=11:
                    self.positions[k] += np.median([x for c,x,y in points if c==k])
                    self.frames[k] += 1
            if 3<=counts["Biru"]+counts["Gelap"]<=11:
                self.group_frames[NAVY] += 1
            self.votes.update({k:min(n, 9)*{"Gelap":.38, "Putih":.65}.get(k,1) for k,n in counts.items() if 2 <= n <= 13})
            # A lone referee or two assistants cannot form a team.
            eligible = Counter({k:n for k,n in self.votes.items() if self.group_frames[k]>=3})
            seen,frames = self.join_navy(eligible,counts)
            self.pale = [a+b for a,b in zip(self.pale,getattr(self.body,"pale",(0,0)))]
            striped = self.join_stripes(eligible,seen,frames)
            # Never mix a base shirt with its own shorts variant.
            valid_pairs = []
            for a,n in eligible.items():
                for b,mass in eligible.items():
                    if a>=b or ("/" in a)!=("/" in b):
                        continue
                    if "/" in a and (a.split("/")[0]!=b.split("/")[0]
                                     or ("/Kaki " in a)!=("/Kaki " in b)):
                        continue
                    valid_pairs.append((min(n,mass),a,b))
            best = []
            if valid_pairs:
                _,a,b = max(valid_pairs)
                best = sorted([(a,eligible[a]),(b,eligible[b])],key=lambda item:-item[1])
            candidate = tuple(sorted(k for k,_ in best))
            if candidate != self.candidate:
                self.candidate = candidate
                self.confirmations = 0
            if len(best)==2 and all(2 <= seen[k] <= 11 for k in candidate):
                self.confirmations += 1
            third = max((frames[k] for k in eligible if k not in candidate and "/" not in k),default=0)
            # Dark shirts gather votes slowly. Two groups seen again and again,
            # far more often than any third colour, are just as certain.
            clear = len(best)==2 and "/" not in candidate[0] and min(frames[k] for k in candidate)>=max(12,3*third)
            # A two-coloured shirt can outvote dark shirts in a few close-ups.
            # Wait while a third colour fills as many frames as the weaker team.
            # One shirt read as two colours in turn fills few of them.
            rival = (len(best)==2 and "/" not in candidate[0] and now-self.voting[0]<PATIENCE
                     and third>=max(.4*self.polls,min(frames[k] for k in candidate)))
            if len(best)==2 and not rival and (best[1][1] >= 36 or clear) and all(seen[k]>=2 for k in candidate) and self.confirmations >= 4 and self.on_field(now):
                self.teams = candidate
                self.locked_at = now
                self.backs.clear()
                if self.body:
                    self.body.striped = striped and "Biru" in candidate
                print(f"Tim dikunci otomatis: {candidate[0]} / {candidate[1]}",flush=True)
                # Provisional until a keeper and supporting defenders are visible.
                a,b = [self.positions[k]/max(1,self.frames[k]) for k in self.teams]
                self.direction = 1 if a<b else -1
        if self.body:
            self.direction = self.orientation.observe(
                now, self.body.keeper, points, self.teams, self.direction)
        if not self.teams:
            return None
        groups = [[(x,y) for c,x,y in points if c == team] for team in self.teams]
        self.tracks,self.screen_speeds = (),[]
        self.visible = [group if len(group)<=13 else [] for group in groups]
        sizes = tuple(map(len,groups))
        if min(sizes)<1 or max(sizes)>13:
            self.previous = None
            return None
        gray = None
        if not self.body:
            gray = cv2.cvtColor(rgb[65:311,20:-20],cv2.COLOR_RGB2GRAY).astype(np.float32)
            gray -= cv2.GaussianBlur(gray,(21,21),4)
        previous, self.previous = self.previous, (now, gray, groups)
        if previous is None:
            return None
        t, last, old = previous
        dt = now-t
        if not .055 <= dt <= .65:
            return None
        if not self.body:
            shift, confidence = cv2.phaseCorrelate(last,gray)
            if confidence<.08 or not np.isfinite(shift).all() or abs(shift[1])>65 or abs(shift[0])>175:
                return None
            tracks = [pair_tracks(old[i],groups[i],shift,dt) for i in range(2)]
            self.screen_speeds = [abs(v) for team in tracks for _,_,v in team]
            tracks = [[(x,y,along(None,(x-v,y),(x,y))) for x,y,v in team] for team in tracks]
        else:
            # Use the same camera estimate for identity assignment and velocity.
            shift = self.body.shift
            if shift is None:
                return None
            tracks = [[],[]]
            new_velocity,moves,renamed,self.screen_speeds = {},{},{},[]
            def move(i,x,y,prev):
                key = i,self.body.ids.get((x,y))
                if key[1] is not None:
                    foot = .46*self.body.sizes.get((x,y),(14,24))[1]
                    moves[key] = x,y+foot,prev[0]+shift[0],prev[1]+shift[1]+foot
                return key
            lookup = {v:k for k,v in previous_ids.items()}
            for i,group in enumerate(groups):
                by_id = []
                for x,y in group:
                    prev = lookup.get(self.body.ids.get((x,y)))
                    if prev is not None and prev in old[i]:
                        vx = (x-prev[0]-shift[0])/dt
                        vy = (y-prev[1]-shift[1])/dt
                        if np.hypot(vx,vy)<150:
                            key = (i,self.body.ids[(x,y)])
                            last_speed = self.velocity.get(key,vx)
                            if vx*last_speed>0:
                                vx = .72*vx+.28*last_speed
                            new_velocity[key] = vx
                            move(i,x,y,prev)
                            by_id.append((x,y,vx))
                # Reconnect short ID gaps only where no established match competes.
                used = {(x,y) for x,y,_ in by_id}
                claimed = {lookup.get(self.body.ids.get(xy)) for xy in used}
                missing = [xy for xy in group if xy not in used]
                free = [xy for xy in old[i] if xy not in claimed]
                tracks[i] = [(x,y) for x,y,_ in by_id]
                self.screen_speeds += [abs(v) for *_,v in by_id]
                for old_one,new_one,vx in nearest_pairs(free, missing, shift, dt):
                    key = move(i,*missing[new_one],free[old_one])
                    renamed[key] = i,previous_ids.get(free[old_one])
                    tracks[i].append(missing[new_one])
                    self.screen_speeds.append(abs(vx))
            self.velocity = new_velocity
            speeds = self.strides.follow(moves,self.body.pitch.view,t,now,renamed)
            tracks = [[(*xy,speeds.get((i,self.body.ids.get(xy)))) for xy in team] for i,team in enumerate(tracks)]
        self.tracks = tracks
        return summarize_tracks(tracks,groups,self.direction)


RUN_SPEED = 2.      # metres per second along the pitch; walking is slower
STRIDE = .45        # seconds over which a speed is measured
PROOF = .25         # seconds a player is followed before his speed counts
FASTEST = 12.       # metres per second; more is a mistaken identity


class Strides:
    """How fast every player moves along the pitch, wherever he is in the picture.

    Pixels mislead: 19 per second are 1.6 metres at the far side and .9 at the
    near side, and one picture to the next is mostly jitter. In 198 s of a SABA
    match 54% of the players that pixels called running went 2 m/s over that
    second, and 20% stood, walked or went the other way. Over STRIDE seconds in
    metres that is 82% and 2%.
    """
    def __init__(self):
        self.paths = {}

    def follow(self,moves,view,before,now,renamed={}):
        """moves: identity -> (x, foot, x before, foot before), the camera movement taken out.

        renamed: identity -> the one this player had in the picture before.
        A speed is None until the player was followed long enough.
        """
        paths,speeds = {},{}
        for key,(x,y,a,b) in moves.items():
            step = along(view,(a,b),(x,y))
            if abs(step)>FASTEST*(now-before):
                continue
            path = self.paths.get(renamed.get(key,key))
            if not path or path[-1][0]!=before:
                path = deque([(before,0.)])
            path.append((now,path[-1][1]+step))
            while len(path)>2 and now-path[1][0]>=STRIDE:
                path.popleft()
            paths[key] = path
            seen = now-path[0][0]
            speeds[key] = (path[-1][1]-path[0][1])/seen if seen>=PROOF else None
        self.paths = paths
        return speeds


def summarize_tracks(tracks, groups, direction):
    """Who runs where. A player whose speed is None was seen, but not long enough.

    Right after a cut nobody's speed is known. That is no picture of a match
    in which nobody runs, so it is not valid.
    """
    sizes = tuple(map(len,groups))
    matches = tuple(map(len,tracks))
    tracks = [[row for row in team if row[2] is not None] for team in tracks]
    signs = (direction,-direction)
    forward, back, chase = [], [], []
    for i,d in enumerate(signs):
        forward.append(sum(1 for _,_,v in tracks[i] if d*v > RUN_SPEED))
        back.append(sum(1 for _,_,v in tracks[i] if d*v < -RUN_SPEED))
        # Both run toward the same goal, with the defender behind in the same lane.
        chase.append(sum(1 for x,y,v in tracks[i] if d*v < -RUN_SPEED and any(
            9 < d*(x-a) < 85 and abs(y-b)<min(48, .17*min(y,b)+9) and d*u < -RUN_SPEED
            for a,b,u in tracks[1-i])))
    xs = sorted(x for g in groups for x,_ in g)
    gap = max((b-a for a,b in zip(xs,xs[1:]) if a<320<b), default=0)
    known = tuple(map(len,tracks))
    valid = min(known)>=1 and sum(known)>=3 and sum(matches)>=max(4,.4*sum(sizes))
    return Movement(sizes,tuple(forward),tuple(back),tuple(chase),gap,sum(matches),valid)

def visible_motion(teams, patterns, now):
    """Only measured, visible players from this sample can have arrows or counts."""
    tracks = [[], []]
    groups = [[], []]
    arrows = {}
    for i,team in enumerate(teams):
        for marker in team:
            groups[i].append((marker.x,marker.y))
            if (patterns.current is None or marker.seen != patterns.last
                    or not 0 <= now-marker.seen <= .25 or marker.speed is None):
                continue
            tracks[i].append((marker.x,marker.y,marker.speed))
            arrows[id(marker)] = (1 if marker.speed>RUN_SPEED else
                                   -1 if marker.speed < -RUN_SPEED else 0)
    if not all(tracks):
        return None, {}
    return summarize_tracks(tracks,groups,patterns.tracker.direction), arrows

class PenaltyTracker:
    """Count visible attackers separately from observed boundary crossings."""
    def __init__(self):
        self.events = deque()
        self.history = deque()
        self.tracks = {}
        self.marks = []
        self.last_outline = None
        self.sequence = 0
        self.source = None
        self.ball_at = None
        self.open = []

    def follow_ball(self,body,now):
        """Move the last seen ball and undecided entrants with the camera."""
        shift = body.shift if body else None
        ball = getattr(body,"ball",None)
        if shift is None or getattr(ball,"discontinuity",False) is True:
            self.ball_at,self.open = None,[]
        else:
            dx,dy = shift
            if self.ball_at:
                t,x,y = self.ball_at
                self.ball_at = (t,x+dx,y+dy) if now-t<=.8 else None
            self.open = [(e,x+dx,y+dy,reach) for e,x,y,reach in self.open if now-e[0]<=.8]
        if (not ball or getattr(ball,"discontinuity",False) is True
                or not getattr(ball,"measured",False) or not isinstance(ball.point,tuple)):
            return
        self.ball_at = (now,*ball.point)
        remaining = []
        for event,x,y,reach in self.open:
            # Too far for a ball at 25 m/s and a player at 8 m/s to have met.
            if hypot(ball.point[0]-x,ball.point[1]-y)>reach+560*(now-event[0]):
                if event in self.events:
                    self.events[self.events.index(event)] = (*event[:2],"tanpa_bola",event[3])
            else:
                remaining.append((event,x,y,reach))
        self.open = remaining

    def observe(self,tracker,sample,now,paused=False):
        body = tracker.body
        mode = tracker.orientation
        ready = mode.manual or (mode.confirmed and not mode.conflict)
        view = body.pitch.view if body and ready and not paused and tracker.teams else None
        outline = getattr(body.pitch,"outline",None) if body and ready and not paused and tracker.teams else None
        if isinstance(outline,PenaltyOutline):
            view = outline
        source = (tracker.teams,tracker.direction)
        if source!=self.source:
            self.__init__()
            self.source = source
        self.follow_ball(None if paused else body,now)
        self.marks = []
        current = {}
        counts = [None,None]
        defenders = [None,None]
        off = [None,None]
        local = isinstance(view,PenaltyOutline)
        if view and tracker.visible:
            for i,sign in enumerate((tracker.direction,-tracker.direction)):
                # A cropped-out box is unobserved, never a measured zero.
                visible = sign==view.side if local else any(
                    0<=view.column(88.5 if sign==1 else 16.5,y)<=640 for y in (95,180,265))
                if visible:
                    counts[i] = defenders[i] = off[i] = 0
            # When ByteTrack drops an ID, accept only unambiguous one-to-one
            # matches in the current projection after translating the old feet.
            candidates = {}
            claims = Counter()
            tracked = set(body.ids.values())
            last = self.last_outline
            continuous = (local and last is not None and view.side==last.side
                          and abs(view.corners[0,1]-last.corners[0,1])<28
                          and abs(view.corners[0,0]-last.corners[0,0])<95
                          and abs(view.corners[3,0]-last.corners[3,0])<160)
            # Use each frame's own field coordinates during a pan. IDs may
            # restart when the global camera motion estimator loses the pitch.
            previous = {}
            if continuous or body.shift is not None:
                for key,(stamp,(a,b),_) in self.tracks.items():
                    if not 0<now-stamp<=.55:
                        continue
                    if continuous:
                        prev = last.ground(a,b)
                    else:
                        dx,dy = body.shift
                        prev = view.ground(a+dx,b+dy)
                    if prev:
                        previous[key] = prev
                for team,x,y in tracker.feet():
                    point = view.ground(x,y)
                    if point is None:
                        continue
                    options = []
                    for key,prev in previous.items():
                        if key[0]!=team:
                            continue
                        distance = hypot(point[0]-prev[0],point[1]-prev[1])
                        if distance<=.65+8*(now-self.tracks[key][0]):
                            options.append((distance,key))
                    options.sort()
                    if options and (len(options)==1 or options[1][0]-options[0][0]>.8):
                        candidates[team,x,y] = [options[0][1]]
                        claims[options[0][1]] += 1
            for i,group in enumerate(tracker.visible):
                sign = tracker.direction if i==0 else -tracker.direction
                for x,y in group:
                    size = body.sizes.get((x,y))
                    if not size:
                        continue
                    foot = (x,y+.46*size[1])
                    point = view.ground(*foot)
                    if point is None:
                        continue
                    if (not local or view.side==-sign) and penalty_depth(point,-sign)>=0:
                        defenders[1-i] = (defenders[1-i] or 0)+1
                    if local and sign!=view.side:
                        continue
                    depth = penalty_depth(point,sign)
                    identity = body.ids.get((x,y))
                    role = "tidak_pasti"
                    if local:
                        ball = body.ball
                        if (sample.seen and ball.point is not None
                                and getattr(ball,"discontinuity",False) is not True):
                            bx,by = ball.point
                            if hypot(bx-foot[0],by-foot[1])>max(45,2*size[1]):
                                role = "tanpa_bola"
                            elif sample.owner==i and identity is not None and sample.identity==identity:
                                role = "pembawa"
                    elif sample.owner>=0 and sample.identity is not None and identity is not None:
                        role = "pembawa" if (i,identity)==(sample.owner,sample.identity) else "tanpa_bola"
                    elif sample.seen and sample.absolute is not None and sample.lateral is not None:
                        if hypot(point[0]-sample.absolute,point[1]-sample.lateral)>4:
                            role = "tanpa_bola"
                    if (role=="tidak_pasti" and local and sample.seen
                            and getattr(body.ball,"discontinuity",False) is not True
                            and sample.owner>=0 and sample.identity is not None):
                        if sample.owner!=i or (identity is not None and identity!=sample.identity):
                            role = "tanpa_bola"
                        elif identity==sample.identity:
                            role = "pembawa"
                    reach = max(45,2*size[1])
                    if role=="tidak_pasti" and self.ball_at:
                        t,bx,by = self.ball_at
                        if hypot(bx-foot[0],by-foot[1])>reach+560*(now-t):
                            role = "tanpa_bola"
                    # Resolve a missing ball across one short gap in field
                    # coordinates. Keep ambiguous nearby players undecided.
                    if role=="tidak_pasti" and local and self.ball_at:
                        t,bx,by = self.ball_at
                        if 0<=now-t<=.34:
                            ground = view.ground(bx,by)
                            if ground and hypot(point[0]-ground[0],point[1]-ground[1])>4+43*(now-t):
                                role = "tanpa_bola"
                    if depth>=0:
                        counts[i] = (counts[i] or 0)+1
                        off[i] = (off[i] or 0)+int(role=="tanpa_bola")
                        self.marks.append((i,*foot,role))
                    key = i,identity
                    prior = key
                    options = candidates.get((i,*foot),[])
                    if (body.shift is None and continuous):
                        prior = None
                    if ((key not in self.tracks or prior is None) and len(options)==1 and claims[options[0]]==1
                            and (options[0][1] not in tracked or body.shift is None)
                            and (identity is None or options[0][1]<0 or body.shift is None)):
                        prior = options[0]
                    if identity is None:
                        self.sequence -= 1
                        key = prior if prior and prior[1] is not None and prior[1]<0 else (i,self.sequence)
                    old = self.tracks.get(prior)
                    armed = depth<=-.65
                    if old and prior in previous:
                        stamp,_,outside = old
                        prev = previous[prior]
                        if prev and hypot(point[0]-prev[0],point[1]-prev[1])<=1+12*(now-stamp):
                            armed = armed or outside
                            if outside and depth>=(.15 if local else .25):
                                if penalty_depth(prev,sign)<depth:
                                    self.events.append((now,i,role,key[1]))
                                    if role=="tidak_pasti":
                                        self.open.append((self.events[-1],*foot,reach))
                                armed = False
                    current[key] = now,foot,armed
        self.last_outline = view if local else None
        self.tracks = current
        self.history.append((now,counts,defenders,off))
        for queue in (self.events,self.history):
            while queue and queue[0][0]<now-185:
                queue.popleft()

    def stats(self,seconds,end):
        rows = [r for r in self.history if end-seconds<r[0]<=end]
        result = {}
        for i,key in enumerate(("a","b")):
            seen = any(r[1][i] is not None for r in rows)
            events = [(t,role,identity) for t,team,role,identity in self.events if team==i and end-seconds<t<=end]
            for j,name in enumerate(("di_kotak","bek_lawan","tanpa_bola_di_kotak"),1):
                value = rows[-1][j][i] if rows and end-rows[-1][0]<=.55 else None
                result[name+"_"+key] = "" if value is None else value
            # At most one player can carry a single ball. This is a
            # snapshot lower bound only, never assign speculative runner IDs.
            count = result["di_kotak_"+key]
            confirmed = result["tanpa_bola_di_kotak_"+key]
            result["minimal_tanpa_bola_"+key] = (
                "" if count=="" else max(confirmed or 0,count-1))
            result["pemain_masuk_"+key] = len(events) if seen else ""
            for role in ("tanpa_bola","pembawa","tidak_pasti"):
                result["masuk_"+role+"_"+key] = sum(r==role for _,r,_ in events) if seen else ""
            groups = 0
            start = None
            players = set()
            for t,_,identity in events:
                if start is None or t-start>1:
                    start = t
                    players.clear()
                if identity not in players and len(players)==1:
                    groups += 1
                players.add(identity)
            result["masuk_bersamaan_"+key] = groups if seen else ""
        return result
