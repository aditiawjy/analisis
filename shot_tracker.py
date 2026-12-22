"""Shots seen on the video: a fast ball towards the goal, or a ball in the goal.

A shot the keeper smothers at his feet usually hides the ball, so the numbers
are a lower bound.
"""
from collections import deque
from math import hypot


GOAL = 34.          # middle of the goal, in metres from the far touchline
CLOSE = 16.5
FASTEST = 45.


class ShotTracker:
    def __init__(self):
        self.done = []       # time, team, distance
        self.waiting = []    # time, side, distance, until the direction is known
        self.clear()

    def clear(self):
        """Never join the ball's path across a camera break."""
        self.path = deque()
        self.joined = float("-inf")
        self.touches = deque()
        self.goal = {1:[],-1:[]}
        self.last = {1:float("-inf"),-1:float("-inf")}

    def observe(self,now,point,touch,direction,stop=False,broken=False):
        """point is the measured ball in metres; direction is None if unsure.

        broken: the ball was found again elsewhere, so its speed is unknown.
        """
        if direction:
            for t,side,distance in self.waiting:
                if now-t<=300:
                    self.done.append((t,"a" if side==direction else "b",distance))
            self.waiting.clear()
        if stop:
            last = self.last
            self.clear()
            self.last = last
            return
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
        self.waiting.append((found[0],side,found[1]))
        if direction:
            self.observe(now,None,None,direction)

    def add(self,t,side,distance,direction):
        """A shot recognised elsewhere, such as a header at the goal."""
        if abs(t-self.last[side])<4:
            return
        self.last[side] = t
        self.waiting.append((t,side,distance))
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
        return result

    def during(self,start,end):
        return {key:sum(k==key and start<t<=end for t,k,_ in self.done) for key in "ab"}
