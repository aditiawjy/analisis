"""Passes cut off by the rival: the ball leaves one team and the other gets it further on.

A tackle is something else: there the rival is already beside the ball when it
goes. Only what was seen clearly counts, so the number is a lower bound.

Every other time the ball changes hands is counted apart, as a ball lost: a
tackle, a loose pass, a clearance. For that both teams have to keep it for a
while, but nobody's place on the pitch has to be known.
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
INFRONT = .4        # seconds before the rival has it in which a team-mate may be that near: the rival stepped in front of him
HANDLED = .4        # seconds after the last touch; with a man that near the ball it is not on its way
STEADY = .6         # seconds between his last two touches when he clearly had it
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
HOLDS,HOLD = 3,.8   # touches of one team, and seconds between the first and the last, that show it has the ball
LATEST = 6.         # seconds from the last touch of one team to the first of the other; later nobody knows what came between


class Interceptions:
    def __init__(self):
        self.done = []      # time, team that won the ball
        self.waiting = []   # time, team, moment the ball left the other one
        self.fresh = []     # the same for those that count, until the names are found
        self.lost = []      # time, team that lost the ball, in whatever way
        self.turned = []    # each of those once more, with the moment it left, until the names are found
        self.leaving = []   # the same before it is known whether that was a shot, with the rest of the line for the log
        self.log = []       # time, team that lost it, metres and seconds on the way, why it is no interception
        self.clear()

    def clear(self):
        """Nothing is joined across a pause."""
        self.touches = deque()      # time, team, ball or None for an unknown place, and distances as below
        self.flight = deque()       # time, ball, metres from it to the nearest man of each team, and to anybody
        self.run = None             # the touches of one team in a row: team, first and last time, how many, ball and distances at the first
        self.has = None             # team that has the ball, its last touch, ball
        self.why = ""               # why the last change was no interception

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
        if not self.touches or self.touches[-1][1]!=touch:
            self.why = ""
        # The nearest one is the man on the ball himself.
        self.touches.append((now,touch,ball,near,away(people)[1] if near and people else 99.))
        left = self.cut_off(touch)
        if left is not None:
            self.waiting.append((now,touch,left))
        self.follow(now,touch,ball,near)

    def follow(self,now,touch,ball,near):
        """Notice when the other team has the ball."""
        run = self.run
        if run is None or run[0]!=touch or now-run[2]>KEPT:
            run = self.run = [touch,now,now,0,ball,near]
        run[2],run[3] = now,run[3]+1
        if self.has and self.has[0]==touch:
            self.has = touch,now,ball or self.has[2]
        elif run[3]>=HOLDS and now-run[1]>=HOLD:
            if self.has and run[1]-self.has[1]<=LATEST:
                loser,left,here = self.has
                there,beside = run[4],run[5]
                length = hypot(here[0]-there[0],here[1]-there[1]) if here and there else None
                # The same man at the same place, his shirt read wrongly for a while.
                if not (length is not None and length<=SAME and run[1]-left<=MOMENT and beside[loser]>RIVAL):
                    self.leaving.append((run[1],loser,left,length,self.why))
            self.has = touch,now,ball

    def no(self,why):
        self.why = why

    def settle(self,now,shots):
        """A shot stopped by a defender or the keeper is no pass.

        Nor did the ball change hands when the first team simply plays on: for a
        moment something else near a rival was taken for the ball.
        """
        while self.leaving and now-self.leaving[0][0]>=SETTLED:
            t,team,left,length,why = self.leaving.pop(0)
            shot = any(key=="ab"[team] and left-1<=at<=t for at,key,*_ in shots)
            if not shot:
                self.lost.append((t,team))
                self.turned.append((t,team,left))
            self.log.append((t,team,length,t-left,"tembakan" if shot else why))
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
                self.turned.append((t,1-team,left))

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
        if len(won) not in (2,3):
            return
        if won[0][0]-won[-1][0]>KEPT:
            return self.no("sentuhan perebut terlalu jarang")
        if len(had)<2 or had[0][0]-had[-1][0]<KNOWN:
            return self.no("tim pengoper cuma sebentar pegang bola")
        if (len(won)==2)!=(min(won[-1][4],won[-2][4])>=ROOM):
            return self.no(self.why or "menunggu sentuhan ketiga")
        if rows and had[-1][0]-rows[-1][0]<=MOMENT:
            (_,_,here,near,_),there = had[-1],rows[-1][2]
            if here and there and hypot(here[0]-there[0],here[1]-there[1])<=SAME and near[winner]>RIVAL:
                return self.no("warna kaus salah baca")
        start,end = had[0][0],won[-1][0]
        left = next((ball for t,_,ball,*_ in had if ball and start-t<=NEARBY),None)
        got = next((ball for t,_,ball,*_ in reversed(won) if ball and t-end<=NEARBY),None)
        if left is None or got is None:
            return self.no("tempat bola tidak diketahui")
        if min(got[0],105-got[0])<GOAL and abs(got[1]-34)<14:
            return self.no("di depan gawang")
        length,spent = hypot(got[0]-left[0],got[1]-left[1]),end-start
        if spent>(SAILING if length>=FAR else FLIGHT):
            return self.no("terlalu lama")
        if not SHORT<=length<=FASTEST*spent:
            return self.no("terlalu dekat" if length<SHORT else "bola melompat")
        way = [(t-start,hypot(ball[0]-left[0],ball[1]-left[1]),near[1-winner],near[winner],near[2])
               for t,ball,*near in self.flight if start<t<end]
        if any(start<t<end and min(ball[0],105-ball[0])<GOAL and abs(ball[1]-34)<14 for t,ball,*_ in self.flight):
            return self.no("lewat depan gawang")        # ARS - RMA, 62:58: cleared after the keeper had stopped a cross
        # MEX - SCO, 78:47: he dribbled on, tackled a second later; only his shirt was not recognised.
        if any(t>=HANDLED and gone<SHORT and 0<anybody<=ARRIVED and rival<=RIVAL for t,gone,_,rival,anybody in way):
            return self.no("masih di kaki")
        if any(t>=.5 and spent-t>INFRONT and mate<=ARRIVED for t,_,mate,*_ in way):
            return self.no("sempat sampai ke kawan")
        if way and spent-way[0][0]>=RACE and all(rival<=BESIDE for _,_,_,rival,_ in way):
            return self.no("adu lari")
        # Still at the feet of the man who dribbles, it is not on its way yet.
        gone = any(t<=SOON and (gone>=max(SHORT,QUICK*t) or rival>=ALONE and min(mate,anybody)>ARRIVED)
                   for t,gone,mate,rival,anybody in way)
        # Never seen in between, and its owner only now and then: one of the two places
        # was read wrongly. SWE - GER, 80:07.
        steady = way or had[0][0]-had[1][0]<=STEADY
        if gone if length>=LONG else steady and length>=QUICK*spent:
            return start
        return self.no("bola tidak terlihat lepas")

    def stats(self,end):
        return {f"potong_operan_{key}_laga":sum(team==i and t<=end for t,team in self.done) for i,key in enumerate("ab")}

    def losses(self,end):
        """Every ball lost to the rival. An interception that was too short to be seen as one is added."""
        found = {}
        for i,key in enumerate("ab"):
            lost = [t for t,team in self.lost if team==i and t<=end]
            cut = [t for t,team in self.done if team==1-i and t<=end]
            found[f"hilang_bola_{key}_laga"] = len(lost)+sum(not any(abs(t-at)<=KEPT for at in lost) for t in cut)
        return found
