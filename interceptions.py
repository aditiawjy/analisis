"""Passes cut off by the rival: the ball leaves one team and the other gets it further on.

A tackle is something else: there the rival is already beside the ball when it
goes. Only what was seen clearly counts, so the number is a lower bound.
"""
from collections import deque
from math import hypot


LONG = 9.5          # metres; over this distance the ball was played, not dribbled
SHORT = 6.5         # a shorter one must also be quick
QUICK = 8.          # metres a second, faster than anybody runs with the ball
FASTEST = 32.       # beyond this one of the two places is wrong
FLIGHT = 3.         # seconds between the last touch of one team and the first of the other
FAR,SAILING = 20.,4.5   # metres of a long ball, and the seconds it may take
ALONE = 2.5         # metres to the nearest rival of a ball on its way
SOON = 1.5          # seconds in which it must be seen like that, or it was lost in a duel
ARRIVED = 2.        # metres to a team-mate: the pass came through and was lost afterwards
KEPT = 3.           # seconds to the second touch of the team that took it
ROOM = 4.           # metres to anybody else; with less a third touch must show who has it
SAME,MOMENT,RIVAL = 4.,1.,6.    # another team at the same place at once, and no rival near: the same man
GOAL = 5.5          # metres from the goal line, where a cross and a shot look alike
KNOWN = .6          # seconds a team is seen on the ball before the pass is its own
NEARBY = 1.         # seconds to a touch whose place is known
SETTLED = 3.        # a shot that was stopped is recognised a little later
STILL,WITHIN = 3,2.     # touches of the first team right after it, and in how many seconds: it never lost the ball
NEXT,LEEWAY = 1.,3.     # seconds after it, and metres of error, in which the ball must still be near that place
BESIDE,RACE = 4.,1.     # metres from the ball and seconds: he ran along with it, a duel and no pass
MEMORY = 8.


class Interceptions:
    def __init__(self):
        self.done = []      # time, team that won the ball
        self.waiting = []   # time, team, moment the ball left the other one
        self.fresh = []     # the same for those that count, until the names are found
        self.clear()

    def clear(self):
        """Nothing is joined across a pause."""
        self.touches = deque()      # time, team, ball or None for an unknown place, and distances as below
        self.flight = deque()       # time, ball, metres from it to the nearest man of each team, and to anybody

    def observe(self,now,touch,ball,players,people=(),shots=(),stop=False):
        """ball, players (team, x, y) and people (x, y) are in metres, shots are (time, "a" or "b", ...).

        people are all persons on the pitch, also those of an unknown team.
        """
        self.settle(now,shots)
        if stop:
            self.clear()
            return
        for rows in (self.touches,self.flight):
            while rows and now-rows[0][0]>MEMORY:
                rows.popleft()
        near = None
        if ball is not None:
            away = lambda places:sorted(hypot(x-ball[0],y-ball[1]) for x,y in places)+[99.,99.]
            near = [away((x,y) for i,x,y in players if i==team)[0] for team in (0,1)]
        if touch is None:
            if ball is not None:
                self.flight.append((now,ball,*near,away(people)[0] if people else 0.))
            return
        # The nearest one is the man on the ball himself.
        self.touches.append((now,touch,ball,near,away(people)[1] if near and people else 99.))
        left = self.cut_off(touch)
        if left is not None:
            self.waiting.append((now,touch,left))

    def settle(self,now,shots):
        """A shot stopped by a defender or the keeper is no pass.

        Nor did the ball change hands when the first team simply plays on: for a
        moment something else near a rival was taken for the ball.
        """
        while self.waiting and now-self.waiting[0][0]>=SETTLED:
            t,team,left = self.waiting.pop(0)
            after = [row[1] for row in self.touches if t<row[0]<=t+WITHIN]
            if after[:1]==[team]:
                del after[0]        # it may have been one touch more
            if len(after)>=STILL and team not in after[:STILL]:
                continue
            if self.misplaced(t):
                continue
            if not any(key=="ab"[1-team] and left-1<=at<=t for at,key,*_ in shots):
                self.done.append((t,team))
                self.fresh.append((t,team,left))

    def misplaced(self,t):
        """The next two sightings are out of reach from there: a mark was taken for the ball."""
        place = next((row[2] for row in self.touches if row[0]==t),None)
        seen = [(at,ball) for at,_,ball,*_ in self.touches]+[(at,ball) for at,ball,*_ in self.flight]
        later = sorted(row for row in seen if row[1] is not None and t<row[0]<=t+NEXT)[:2]
        return place is not None and len(later)==2 and all(
            hypot(ball[0]-place[0],ball[1]-place[1])>FASTEST*(at-t)+LEEWAY for at,ball in later)

    def cut_off(self,winner):
        """When the ball left the other team, or None if this was no such pass."""
        rows = list(self.touches)
        won,had = [],[]
        while rows and rows[-1][1]==winner:
            won.append(rows.pop())
        while rows and rows[-1][1]!=winner:
            had.append(rows.pop())
        # The second touch settles it. A shirt read wrongly for a moment gives
        # the other team two touches in between, never a longer spell.
        if len(won) not in (2,3) or won[0][0]-won[-1][0]>KEPT or len(had)<2 or had[0][0]-had[-1][0]<KNOWN:
            return
        if (len(won)==2)!=(min(won[-1][4],won[-2][4])>=ROOM):
            return
        if rows and had[-1][0]-rows[-1][0]<=MOMENT:
            (_,_,here,near,_),there = had[-1],rows[-1][2]
            if here and there and hypot(here[0]-there[0],here[1]-there[1])<=SAME and near[winner]>RIVAL:
                return
        start,end = had[0][0],won[-1][0]
        left = next((ball for t,_,ball,*_ in had if ball and start-t<=NEARBY),None)
        got = next((ball for t,_,ball,*_ in reversed(won) if ball and t-end<=NEARBY),None)
        if left is None or got is None or min(got[0],105-got[0])<GOAL and abs(got[1]-34)<14:
            return
        length,spent = hypot(got[0]-left[0],got[1]-left[1]),end-start
        if spent>(SAILING if length>=FAR else FLIGHT) or not SHORT<=length<=FASTEST*spent:
            return
        way = [(t-start,hypot(ball[0]-left[0],ball[1]-left[1]),near[1-winner],near[winner],near[2])
               for t,ball,*near in self.flight if start<t<end]
        if any(t>=.5 and mate<=ARRIVED for t,_,mate,*_ in way):
            return
        if way and spent-way[0][0]>=RACE and all(rival<=BESIDE for _,_,_,rival,_ in way):
            return
        # Still at the feet of the man who dribbles, it is not on its way yet.
        gone = any(t<=SOON and (gone>=max(SHORT,QUICK*t) or rival>=ALONE and min(mate,anybody)>ARRIVED)
                   for t,gone,mate,rival,anybody in way)
        if gone if length>=LONG else length>=QUICK*spent:
            return start

    def stats(self,end):
        return {f"potong_operan_{key}_laga":sum(team==i and t<=end for t,team in self.done) for i,key in enumerate("ab")}
