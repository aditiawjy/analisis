"""Passes that a defender could have cut off but let go by.

The ball passes within his reach on its way, and still arrives at a team-mate of
the one who played it. Not on the attackers' half, where it does not hurt. The
height of the ball is not known, so long balls, which mostly go over him, are
left out. Only what was seen clearly counts.
"""
from collections import deque
from math import hypot

from possession_tracker import relative

HALF = 60.          # metres from the defenders' own goal line
REACH = 2.          # metres from the ball to the defender it passes
FREE = 2.5          # metres from where it was played and from where it arrived: nearer it is a duel with one of those two
SHORT,LONG = 8.,25.     # metres of a pass that counts
QUICK,FASTEST = 7.,32.  # metres a second; slower it was dribbled, faster one of the places is wrong
FLIGHT = 3.         # seconds it may take
PICTURES = 3        # pictures of the ball on its way
STRAIGHT = 2.5      # metres the ball may be beside the line between both ends
KEPT = 2            # touches of the team that got it, so one shirt read wrongly is no pass that arrived
AGAIN = 2.          # seconds after which the same team can miss another one


class MissedCuts:
    def __init__(self):
        self.done = []      # time the ball passed him, defending team
        self.fresh = []     # the same, until the name is found
        self.clear()

    def clear(self):
        """Nothing is joined across a pause or a change of direction."""
        self.left = None            # last touch of the team on the ball: time, team, ball
        self.way = deque()          # since then: time, ball, metres to the nearest man of each team
        self.got = None             # a pass that seems to have arrived: touches so far, time, team, moment to report

    def observe(self,now,touch,ball,players,direction,stop=False):
        """ball and players (team, x, y) in metres; direction: +1 when team 0 attacks to the right, None while unsure."""
        if stop or not direction:
            self.clear()
            return
        if ball is None:
            return
        if self.left and now-self.left[0]>FLIGHT:
            self.left = None
            self.way.clear()
        if touch is None:
            if self.left:
                near = [min((hypot(x-ball[0],y-ball[1]) for i,x,y in players if i==team),default=99.) for team in (0,1)]
                self.way.append((now,ball,near))
            return
        if self.got:
            count,team,passed = self.got
            if touch!=team:
                self.got = None         # he, or somebody beside him, got it after all
            elif count+1<KEPT:
                self.got = count+1,team,passed
            else:
                self.got = None
                if not any(i==1-team and passed-t<AGAIN for t,i in self.done[-3:]):
                    self.done.append((passed,1-team))
                    self.fresh.append((passed,1-team))
        if self.left and self.left[1]==touch:
            passed = self.passed(now,ball,direction)
            if passed is not None:
                self.got = 1,touch,passed
        self.left = now,touch,ball
        self.way.clear()

    def passed(self,now,ball,direction):
        """When the pass that ends here went by a defender within his reach, or None."""
        start,team,here = self.left
        length,spent = hypot(ball[0]-here[0],ball[1]-here[1]),now-start
        if not SHORT<=length<=LONG or not QUICK*spent<=length<=FASTEST*spent or len(self.way)<PICTURES:
            return None
        along = (ball[0]-here[0])/length,(ball[1]-here[1])/length
        beside = lambda p:abs((p[0]-here[0])*along[1]-(p[1]-here[1])*along[0])
        if any(beside(place)>STRAIGHT for _,place,_ in self.way):
            return None             # somebody touched it on the way, or something else was taken for the ball
        own = direction if team==1 else -direction      # the way the defenders attack
        close = [(near[1-team],t) for t,p,near in self.way
                 if near[1-team]<=REACH and near[1-team]<near[team] and relative(p[0],own)<=HALF
                 and FREE<=hypot(p[0]-here[0],p[1]-here[1]) and FREE<=hypot(p[0]-ball[0],p[1]-ball[1])]
        return min(close)[1] if close else None

    def stats(self,end):
        return {f"gagal_potong_{key}_laga":sum(team==i and t<=end for t,team in self.done) for i,key in enumerate("ab")}
