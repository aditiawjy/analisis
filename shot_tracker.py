"""Shots seen on the video: a fast ball towards the goal, or a ball in the goal.

The ball is often lost the moment it is kicked. Then a shot is inferred: an
attacker had the ball in front of goal, and next it is back near the goal line
or the broadcast cuts away. Shots nobody could see still make the numbers a
lower bound.
"""
from collections import deque
from math import hypot


GOAL = 34.          # middle of the goal, in metres from the far touchline
CLOSE = 16.5
FASTEST = 45.
FRONT = 18.         # an attacker on the ball this close, not out wide, is danger
WIDE = 15.
LATEST = 3.5        # seconds from the last touch to the sign that he shot


class ShotTracker:
    def __init__(self):
        self.done = []       # time, team, distance
        self.waiting = []    # time, side, distance, team or None, until the direction is known
        self.inferred = []   # time, team; those of done that were not seen flying
        self.dangers = []    # time, team, distance; an attacker on the ball in front of goal
        self.told = None     # when the last shot was noticed, team, distance
        self.clear()

    def clear(self):
        """Never join the ball's path across a camera break."""
        self.path = deque()
        self.joined = float("-inf")
        self.touches = deque()
        self.air = deque(maxlen=5)   # time, isolated highlights in metres
        self.threat = None   # last touch in front of a goal: time, team, side, distance, depth, y
        self.origin = None   # last touch within shooting range: time, team, side, distance, depth, y
        self.seen = float("-inf")
        self.cut = None
        self.goal = {1:[],-1:[]}
        self.last = {1:float("-inf"),-1:float("-inf")}

    def observe(self,now,point,touch,direction,stop=False,broken=False,cut=False):
        """point is the measured ball in metres; direction is None if unsure.

        broken: the ball was found again elsewhere, so its speed is unknown.
        cut: the stop is a close-up or replay, not a frozen or hidden video.
        """
        if direction:
            for t,side,distance,team in self.waiting:
                if now-t<=300 and team in (None,0 if side==direction else 1):
                    key = "a" if side==direction else "b"
                    self.done.append((t,key,distance))
                    if team is not None:
                        self.inferred.append((t,key))
                    if now-t<=6:
                        self.told = now,key,distance
            self.waiting.clear()
        if stop:
            last,threat,since = self.last,self.threat,self.cut
            self.clear()
            self.last = last
            if cut and threat:
                self.cut = now if since is None else since
                if self.cut-threat[0]>LATEST:
                    return
                self.threat = threat
                # A flicker is no cut.
                if now-self.cut>=1:
                    self.infer(now,direction)
            return
        if self.cut is not None:
            self.cut = self.threat = None
        while self.path and now-self.path[0][0]>4:
            self.path.popleft()
        while self.touches and now-self.touches[0][0]>3:
            self.touches.popleft()
        if touch is not None:
            self.touches.append((now,touch))
        if point is None:
            return
        if broken:
            self.joined = now
        self.path.append((now,*point))
        side = 1 if point[0]>52.5 else -1
        self.watch(now,point,touch,side,direction)
        found = self.fast(side) or self.in_goal(side,now)
        if not found or now-self.last[side]<4:
            return
        # A defender playing the ball back to his keeper is not a shot.
        if direction and self.touches:
            attacker = 0 if side==direction else 1
            teams = [team for _,team in self.touches]
            if attacker not in teams and len(teams)>=2:
                return
        self.last[side] = now
        self.threat = self.origin = None
        self.waiting.append((found[0],side,found[1],None))
        if direction:
            self.observe(now,None,None,direction)

    def watch(self,now,point,touch,side,direction):
        """Remember who had the ball in front of goal, and notice where it went."""
        depth,across = self.depth(point[0],side),abs(point[1]-GOAL)
        hidden,self.seen = now-self.seen,now
        threat = self.threat
        if threat and (side!=threat[2] or depth>24 or now-threat[0]>LATEST):
            threat = self.threat = None
        if touch is not None and direction and self.passing(touch,side,direction):
            touch = None
        if threat and touch is None:
            gain,moved = threat[4]-depth,hypot(threat[4]-depth,point[1]-threat[5])
            if moved>=10 and gain<.25*moved:
                # Seen travelling sideways: a pass or a cross, not his shot.
                threat = self.threat = None
        if touch is None and self.struck(now,point,depth):
            self.infer(now,direction)
            return
        if (threat and touch is None and hidden>=.45 and depth<=4.5 and threat[4]-depth>=3
                and GOAL-24<=point[1]<=GOAL+9):
            # Later than this the defender may have passed it back himself.
            self.infer(now,direction,duel=now-threat[0]<=1 and GOAL-8<=point[1]<=GOAL+5)
            return
        distance = hypot(depth,across)
        if self.long(now,point,touch,side,depth):
            self.infer(now,direction,self.origin)
            return
        if touch is None:
            return
        self.origin = (now,touch,side,distance,depth,point[1]) if 14<=depth<=36 and across<=20 else None
        if depth>FRONT or across>WIDE:
            self.threat = None
            return
        self.threat = now,touch,side,distance,depth,point[1]
        if direction and touch==(0 if side==direction else 1):
            key = "ab"[touch]
            if not any(k==key and now-t<=3 for t,k,_ in self.dangers[-2:]):
                self.dangers.append((now,key,distance))

    def passing(self,touch,side,direction):
        """A ball that flies past a defender towards his goal is not his."""
        if not self.threat or touch==(0 if side==direction else 1) or len(self.path)<2:
            return False
        (t,x,y),(now,u,v) = self.path[-2],self.path[-1]
        return (t>=self.joined and 0<now-t<=.45 and self.depth(u,side)<self.depth(x,side)
                and 16<=hypot(u-x,v-y)/(now-t)<=FASTEST)

    def struck(self,now,point,depth):
        """From the last touch in front of goal to the goal line, faster than anyone runs."""
        if not self.threat or depth>4.5:
            return False
        t,_,_,_,far,y = self.threat
        gain,dt = far-depth,now-t
        if gain<5 or not 0<dt<=1 or not 16<=hypot(gain,point[1]-y)/dt<=FASTEST:
            return False
        return GOAL-16<=y+(point[1]-y)*far/gain<=GOAL+9

    def long(self,now,point,touch,side,depth):
        """Kicked from range and next seen close to the goal, too fast for a pass."""
        if not self.origin or touch is not None or depth>9:
            return False
        t,_,start,_,far,y = self.origin
        gain,dt = far-depth,now-t
        if start!=side or not 0<dt<=2.2 or gain<10 or not 14<=hypot(gain,point[1]-y)/dt<=FASTEST:
            return False
        # Straight on to the goal line, with more room at the far side as in fast().
        return GOAL-16<=y+(point[1]-y)*far/gain<=GOAL+9

    def scramble(self,team):
        """One touch by this team right after the other one had the ball.

        In a duel the nearest player is easily the wrong one.
        """
        teams = [q for _,q in self.touches]
        return len(teams)>=3 and teams[-1]==team and teams.count(team)==1

    def infer(self,now,direction,source=None,duel=False):
        t,team,side,distance = (source or self.threat)[:4]
        self.threat = self.origin = None
        attacker = 0 if side==direction else 1
        if duel and self.scramble(team):
            team = attacker if direction else None
        if now-self.last[side]<4 or (direction and team!=attacker):
            return
        self.last[side] = now
        self.waiting.append((t,side,distance,team))
        if direction:
            self.observe(now,None,None,direction)

    def danger(self,now,direction):
        """Team and distance while an attacker has the ball in front of goal."""
        if not self.threat or not direction or not 0<=now-self.threat[0]<=2:
            return None
        team,side,distance = self.threat[1:4]
        return ("ab"[team],distance) if team==(0 if side==direction else 1) else None

    def scored(self,t,key):
        """A goal on the board proves a shot, even one that was never seen."""
        if not any(k==key and -15<=stamp-t<=5 for stamp,k,_ in self.done):
            self.done.append((t,key,float("inf")))
            self.inferred.append((t,key))

    def flying(self,now,spots,direction):
        """A shot in the air casts no shadow nearby, so the ball tracker drops it.

        Specks on the turf stay put. Only one highlight that moves evenly and
        fast at the goal in three pictures in a row is a shot.
        """
        if self.air and now-self.air[-1][0]>.35:
            self.air.clear()
        best = None
        for x,y in spots:
            side = 1 if x>52.5 else -1
            if self.depth(x,side)<=14:
                path = self.flight([(now,x,y)],len(self.air)-1)
                if len(path)>=3 and self.on_target(path,side) and (best is None or len(path)>len(best[1])):
                    best = side,path
        self.air.append((now,tuple(spots)))
        if best:
            side,path = best
            self.add(path[-1][0],side,self.distance(path[-1],side),direction)

    def flight(self,path,k):
        """Extend a path backwards in time as long as its speed stays even."""
        if k<0:
            return path
        t,spots = self.air[k]
        end,best = path[-1],path
        for x,y in spots:
            dt = end[0]-t
            v = (end[1]-x)/dt,(end[2]-y)/dt
            if not 14<=hypot(*v)<=50:
                continue
            if len(path)>1:
                after = path[-2]
                gap = after[0]-end[0]
                w = (after[1]-end[1])/gap,(after[2]-end[2])/gap
                if hypot(v[0]-w[0],v[1]-w[1])>.35*max(hypot(*v),hypot(*w)):
                    continue
            found = self.flight(path+[(t,x,y)],k-1)
            if len(found)>len(best):
                best = found
        return best

    def on_target(self,path,side):
        end,start = path[0],path[-1]
        far = self.depth(start[1],side)
        gain,length = far-self.depth(end[1],side),hypot(end[1]-start[1],end[2]-start[2])
        if (length<5 or length/(end[0]-start[0])<20 or gain<.55*length
                or far>35 or abs(start[2]-GOAL)>20):
            return False
        return GOAL-24<=start[2]+(end[2]-start[2])*far/gain<=GOAL+9

    def add(self,t,side,distance,direction):
        """A shot recognised elsewhere, such as a header at the goal."""
        if abs(t-self.last[side])<4:
            return
        self.last[side] = t
        self.waiting.append((t,side,distance,None))
        if direction:
            self.observe(t,None,None,direction)

    @staticmethod
    def depth(x,side):
        return 105-x if side==1 else x

    def fast(self,side):
        """At least two steps in a row, quick and straight at the goal."""
        path = list(self.path)
        if self.depth(path[-1][1],side)>14:
            return None
        run = [path[-1]]
        for a,b in zip(reversed(path[:-1]),reversed(path[1:])):
            dt = b[0]-a[0]
            gain = self.depth(a[1],side)-self.depth(b[1],side)
            speed = hypot(b[1]-a[1],b[2]-a[2])/dt if dt>0 else 0
            if a[0]<self.joined or dt>.45 or not 16<=speed<=FASTEST or gain<.55*speed*dt:
                break
            run.append(a)
        if len(run)<3:
            return None
        end,start = run[0],run[-1]
        length = hypot(end[1]-start[1],end[2]-start[2])
        gain = self.depth(start[1],side)-self.depth(end[1],side)
        # A ball in the air appears further away, so the far side gets more room.
        aim = start[2]+(end[2]-start[2])*self.depth(start[1],side)/gain
        if (length/(end[0]-start[0])<20 or length<5 or self.depth(start[1],side)>35
                or abs(start[2]-GOAL)>20 or not GOAL-24<=aim<=GOAL+9):
            return None
        return start[0],self.distance(start,side)

    def in_goal(self,side,now):
        """The ball lies on the goal line between the posts, soon after the box."""
        t,x,y = self.path[-1]
        hits = self.goal[side]
        if self.depth(x,side)>1.6 or not GOAL-8<=y<=GOAL+5:
            hits.clear()
            return None
        hits.append(now)
        if len(hits)<2 or hits[-1]-hits[0]<.15:
            return None
        for p in reversed(self.path):
            if p[0]<hits[0] and 6<=self.depth(p[1],side)<=30 and abs(p[2]-GOAL)<=20:
                return (p[0],self.distance(p,side)) if hits[0]-p[0]<=3 else None
        return None

    def distance(self,p,side):
        return hypot(self.depth(p[1],side),p[2]-GOAL)

    def stats(self,end):
        result = {}
        for name,seconds in (("30s",30),("60s",60),("laga",None)):
            for key in "ab":
                shots = [d for t,k,d in self.done if k==key and t<=end and (seconds is None or t>end-seconds)]
                result[f"tembakan_{key}_{name}"] = len(shots)
                result[f"tembakan_dekat_{key}_{name}"] = sum(d<=CLOSE for d in shots)
                for field,rows in (("tembakan_dugaan",self.inferred),("bahaya",self.dangers)):
                    result[f"{field}_{key}_{name}"] = sum(
                        row[1]==key and row[0]<=end and (seconds is None or row[0]>end-seconds) for row in rows)
        return result

    def during(self,start,end):
        return {key:sum(k==key and start<t<=end for t,k,_ in self.done) for key in "ab"}
