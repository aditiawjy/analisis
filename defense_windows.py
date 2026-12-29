"""Observed exposures by defending team, in seconds of the live recording."""
from collections import deque
from math import hypot

METRICS = (
    ("bebas","Penyerang bebas di depan gawang"),
    ("gagal_kejar","Bek gagal mengejar"),
    ("ruang","Ruang tembak >3 m"),
    ("cepat","Serangan cepat dari tengah"),
    ("belum_siap","Pertahanan belum siap"),
)
WINDOWS = (30,60)


class DefenseWindows:
    def __init__(self):
        self.events = deque()
        self.breaches = deque()
        self.phase = 0
        self.evidence = deque()
        self.last_control = None
        self.samples = deque()
        self.clear()

    def clear(self):
        self.phase += 1
        self.side = self.way = self.last = self.central = None
        self.used = set()
        self.pending = {}
        self.race = deque()

    def infer_attack(self,now,ball,players,direction,crossed,entered,touch):
        """Only for defensive assessment. Never award possession for proximity."""
        x,y = ball
        attacker = int((x-52.5)*direction<0)
        side = 1-attacker
        depth = min(x,105-x)
        if depth>45 or touch==side:
            return None
        if self.last_control and self.last_control[1]==side and now-self.last_control[0]<.7:
            return None
        near = [min((hypot(x-a,y-b) for i,a,b,_ in players if i==team),default=999)
                for team in (attacker,side)]
        if near[1]==999 or near[1]<near[0]+1:
            return None
        support = side in crossed or attacker==entered or touch==attacker
        if near[0] <= (3 if support else 1.8):
            return attacker
        return None

    def observe(self,now,ball,players,people,direction,owner,stop=False,*,
                crossed=(),entered=None,touch=None,reliable=True):
        """Players are (team,x,y,track ID), with coordinates in pitch metres."""
        for rows in (self.events,self.samples,self.breaches,self.evidence):
            while rows and rows[0][0]<=now-185:
                rows.popleft()
        if stop or not direction or (self.last is not None and now-self.last>2.5):
            self.clear()
        if stop or not direction:
            self.last_control = None
            return
        if ball is None:
            return
        confirmed = owner in (0,1)
        if confirmed:
            self.last_control = now,owner
        elif reliable:
            owner = self.infer_attack(now,ball,players,direction,crossed,entered,touch)
        if owner not in (0,1):
            return
        side = 1-owner
        way = direction if owner==0 else -direction
        def depth(x):
            return 105-x if way==1 else x
        mates = [(depth(x),y) for i,x,y,_ in players if i==owner]
        backs = [(depth(x),y,k) for i,x,y,k in players if i==side]
        d,y = depth(ball[0]),ball[1]
        if len(backs)<2 or not mates or min(hypot(x-d,v-y) for x,v in mates)>3:
            return
        if d>65:
            self.clear()
            return
        if self.side!=side or self.way!=way:
            self.clear()
        self.side,self.way = side,way
        if 43<=d<=62:
            if self.used:
                self.clear()
                self.side,self.way = side,way
            if self.central is None:
                self.central = now
        self.last = now
        if d>45:
            return
        # Unknown shirts can be defenders. Keep them as potential blockers.
        obstacles = [(x,v) for x,v,_ in backs]
        for px,v in people:
            x = depth(px)
            if not any(hypot(x-a,v-b)<.9 for a,b in mates+obstacles):
                obstacles.append((x,v))
        self.samples.append((now,side))
        in_box = d<=16.5 and abs(y-34)<=20.16
        box_run = any(x<=16.5 and abs(v-34)<=20.16 for x,v in mates)
        backed = (side in crossed or entered==owner or touch==owner)
        grade = 2 if confirmed else int(backed)
        self.evidence.append((now,side,grade,self.phase))
        front = sum(x<d-1 and abs(v-34)<=22 and not (x<6 and abs(v-34)<8)
                    for x,v in obstacles)
        lane = abs(y-34)<=min(16,.85*d) and d>=4 and hypot(d,y-34)<=24
        room = min(hypot(x-d,v-y) for x,v in obstacles)
        free = any(3<=x<=16.5 and abs(v-34)<=12 and
                   all(hypot(x-a,v-b)>4 for a,b in obstacles) for x,v in mates)
        # Require a measured defender who was level or ahead and fell behind.
        ids = {k:x for x,v,k in backs if k is not None and abs(v-y)<=10}
        while self.race and now-self.race[0][0]>1.4:
            self.race.popleft()
        beaten = any(now-t>=.4 and start-d>=5*(now-t) and
                     any(k in ids and start-6<=x<=start+1 and d+2<ids[k]<x-.4
                         and ids[k]-d>x-start+2 for k,x in before.items())
                     for t,start,before in self.race)
        self.race.append((now,d,ids))
        quick = self.central is not None and 0<now-self.central<=8 and d<=22
        # A runner reaching a pass beyond the line is additional evidence,
        # not automatically an unmarked player or a failed recovery.
        penetration = in_box and box_run and (entered==owner or side in crossed)
        conditions = (free and d<=25, beaten and abs(y-34)<=22, lane and room>3,
                      quick, d<=28 and abs(y-34)<=20 and front<=1 and
                      sum(x>=d-1 for x,_,_ in backs)>=2 and len(people)>=5)
        checks = {key:active for (key,_),active in zip(METRICS,conditions)}
        checks["tembus"] = penetration
        for key,active in checks.items():
            if not active:
                self.pending.pop(key,None)
                continue
            before = self.pending.get(key)
            self.pending[key] = now
            if before is not None and 0<now-before<=.45 and key not in self.used:
                if key!="tembus":
                    self.events.append((now,side,key))
                self.used.add(key)
                # Speed alone does not prove the defence was beaten.
                if key!="cepat":
                    self.breaches.append((now,side,self.phase,key))

    def confidence(self,end,seconds,side):
        """Evidence strength, not a probability. Weakest contributing phase limits the grade."""
        start = end-seconds
        phases = {p for t,i,p,_ in self.breaches if i==side and start<t<=end}
        rows = [(t,g,p) for t,i,g,p in self.evidence if i==side and start<t<=end]
        if len(rows)<2:
            return "rendah" if self.counts(end,seconds,side) is not None else "-"
        # With no breach, grade coverage across all observed attacks.
        groups = {}
        for t,g,p in rows:
            if not phases or p in phases:
                groups.setdefault(p if phases else None,[]).append((t,g))
        if not groups or phases.difference(groups):
            return "rendah"
        levels = []
        for values in groups.values():
            direct = [t for t,g in values if g==2]
            if len(direct)>=5 and direct[-1]-direct[0]>=.6 and len(direct)*2>=len(values):
                levels.append(2)
            elif sum(g>=1 for _,g in values)>=2 or (len(values)>=5 and values[-1][0]-values[0][0]>=.6):
                levels.append(1)
            else:
                levels.append(0)
        return ("rendah","sedang","tinggi")[min(levels)]

    def verdict(self,end,seconds,side):
        if self.counts(end,seconds,side) is None:
            return "Data kurang"
        phases = {}
        for t,i,phase,key in self.breaches:
            if i==side and end-seconds<t<=end:
                phases.setdefault(phase,set()).add(key)
        count = len(phases)
        if count>=2 and any(keys & {"bebas","ruang","gagal_kejar","tembus"} for keys in phases.values()):
            return f"MUDAH DITEMBUS ({count}x)"
        return "Ada celah" if count else "Belum terlihat celah"

    def counts(self,end,seconds,side):
        if sum(end-seconds<t<=end and i==side for t,i in self.samples)<2:
            return None
        return tuple(sum(end-seconds<t<=end and i==side and k==key for t,i,k in self.events)
                     for key,_ in METRICS)

    def stats(self,end):
        result = {}
        for seconds in WINDOWS:
            for i,side in enumerate("ab"):
                row = self.counts(end,seconds,i)
                for j,(key,_) in enumerate(METRICS):
                    result[f"bertahan_{key}_{side}_{seconds}s"] = row[j] if row else ""
        return result
