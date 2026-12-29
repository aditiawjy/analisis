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
        self.samples = deque()
        self.clear()

    def clear(self):
        self.phase += 1
        self.side = self.way = self.last = self.central = None
        self.used = set()
        self.pending = {}
        self.race = deque()

    def observe(self,now,ball,players,people,direction,owner,stop=False):
        """Players are (team,x,y,track ID), with coordinates in pitch metres."""
        for rows in (self.events,self.samples,self.breaches):
            while rows and rows[0][0]<=now-185:
                rows.popleft()
        if stop or not direction or (self.last is not None and now-self.last>2.5):
            self.clear()
        if stop or not direction or ball is None or owner not in (0,1):
            return
        side = 1-owner
        way = direction if owner==0 else -direction
        if self.side!=side or self.way!=way:
            self.clear()
        self.side,self.way = side,way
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
        conditions = (free and d<=25, beaten and abs(y-34)<=22, lane and room>3,
                      quick, d<=28 and abs(y-34)<=20 and front<=1 and
                      sum(x>=d-1 for x,_,_ in backs)>=2 and len(people)>=5)
        for (key,_),active in zip(METRICS,conditions):
            if not active:
                self.pending.pop(key,None)
                continue
            before = self.pending.get(key)
            self.pending[key] = now
            if before is not None and 0<now-before<=.45 and key not in self.used:
                self.events.append((now,side,key))
                self.used.add(key)
                # Speed alone does not prove the defence was beaten.
                if key!="cepat":
                    self.breaches.append((now,side,self.phase,key))

    def verdict(self,end,seconds,side):
        if self.counts(end,seconds,side) is None:
            return "Data kurang"
        phases = {}
        for t,i,phase,key in self.breaches:
            if i==side and end-seconds<t<=end:
                phases.setdefault(phase,set()).add(key)
        count = len(phases)
        if count>=2 and any(keys & {"bebas","ruang","gagal_kejar"} for keys in phases.values()):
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
