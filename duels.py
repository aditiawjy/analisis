"""Defenders who stop an attacker: he runs at goal, a defender stands in his way, and he gets no further.

A pass that is cut off is counted elsewhere (interceptions.py). Here the
attacker has the ball at his feet, and one of three things ends it: the
defence takes the ball, he comes to a standstill, or he has to play it back.
Only what was seen clearly counts, so the numbers are a lower bound.
"""
from collections import deque
from math import hypot
from statistics import median_low


HALF = 52.5         # metres from the goal attacked; further away nobody has to be stopped
CLOSE = 3.5         # metres from the ball to the defender in the way
AHEAD = .3          # metres he must be nearer to the goal than the ball
AT_FEET = 1.        # seconds since the attackers' last touch in which the ball is still theirs
STAND = 1.8         # seconds in the way ...
GAIN = 1.5          # ... in which the attacker came no more than this many metres nearer to the goal
SHARE = .6          # part of the pictures in which the defender must be seen in the way
PICTURES = 6        # pictures of the ball within that time
PAST = 4.           # metres nearer to the goal, with nobody in the way any more: he got through
AWAY = 7.           # metres from the last touch: the ball was played on
BACK = 3.           # metres further from the goal than where he was met: played back
HELD = 5            # pictures with a defender in the way before that; a mere glimpse had 3, real ones 8 and more
TOOK = 2.           # seconds between the two touches of a defender who won the ball
ROBBED = 4.          # metres from the ball in which the robbed attacker still is; otherwise it is he himself, his shirt read wrongly
FASTEST,LEEWAY = 32.,2.     # metres a second, and metres of error; beyond this the map of the pitch has jumped
LOST = 1.5          # seconds without the ball after which nothing is known any more
LONGEST = 8.
# 29 to 31 December 2026, 212,000 pictures: a shot followed within 9 seconds after 15 of 35 of these, after 18 of
# 169 duels the defence won, and after 1 of 10 in which another defender was still in front.
MET = 3             # pictures with a defender in the way before he counts as beaten
BEHIND = 5.         # metres from the ball in which the beaten one still is, no longer nearer to the goal
AGAIN = 3.          # seconds after which the same defence can stop somebody anew


class Duels:
    def __init__(self):
        self.done = []      # time, defending team, how: "rebut", "tahan" or "mundur"
        self.fresh = []     # time and team, until the defender's name is found
        self.lost = []      # time he was last in the way, defending team: the attacker went past him
        self.fresh_lost = []
        self.clear()

    def clear(self):
        """Nothing is joined across a pause or a change of direction."""
        self.owner = None           # time, team, ball at the last touch
        self.trail = deque()        # time, metres to the goal, a defender in the way
        self.active = None          # attacking team, start, metres to the goal then
        self.taken = None           # first touch of the defenders
        self.last = None            # time and ball of the picture before

    def observe(self,now,touch,ball,players,direction,stop=False):
        """ball and players (team, x, y) in metres; direction: +1 when team 0 attacks to the right, None while unsure."""
        if stop or not direction:
            self.clear()
            return
        if self.active and (now-self.trail[-1][0]>LOST or now-self.active[1]>LONGEST):
            self.finish(now,None)
        if ball is None:
            return
        if self.last and hypot(ball[0]-self.last[1][0],ball[1]-self.last[1][1])>FASTEST*(now-self.last[0])+LEEWAY:
            self.clear()            # BAR - RSO, 53rd minute: nine metres in a tenth of a second
        self.last = now,ball
        if touch is not None and self.active and touch!=self.active[0]:
            # One touch in a duel is not a ball won yet. RSO, white with a blue back, is
            # taken for BAR when a man turns round; then no attacker is left near the ball.
            if not any(i==self.active[0] and hypot(x-ball[0],y-ball[1])<=ROBBED for i,x,y in players):
                pass
            elif self.taken is not None and now-self.taken<=TOOK:
                self.finish(now,"rebut")
            else:
                self.taken = now
        elif touch is not None:
            self.taken = None
            if self.owner and self.owner[1]!=touch:
                self.trail.clear()
            self.owner = now,touch,ball
        if not self.owner:
            return
        team = self.owner[1]
        goal = 105. if (direction if team==0 else -direction)==1 else 0.
        away = hypot(goal-ball[0],34-ball[1])
        if abs(goal-ball[0])>HALF:
            # Played back over the halfway line it is still played back.
            self.finish(now,"mundur" if self.sent_back(away) else None)
            return
        blocked = any(i!=team and hypot(x-ball[0],y-ball[1])<=CLOSE and away-hypot(goal-x,34-y)>=AHEAD for i,x,y in players)
        if not self.active:
            if blocked and touch==team:
                self.active = team,now,away
                self.trail.clear()
                self.trail.append((now,away,True))
            return
        self.trail.append((now,away,blocked))
        if hypot(ball[0]-self.owner[2][0],ball[1]-self.owner[2][1])>AWAY:
            self.finish(now,"mundur" if self.sent_back(away) else None)
        elif touch==team and self.active[2]-away>=PAST and not blocked:
            met = [row[0] for row in self.trail if row[2]]
            if len(met)>=MET and any(i!=team and hypot(x-ball[0],y-ball[1])<=BEHIND and hypot(goal-x,34-y)-away>-AHEAD for i,x,y in players):
                if not any(i==1-team and met[-1]-t<AGAIN for t,i in self.lost[-3:]):
                    self.lost.append((met[-1],1-team))
                    self.fresh_lost.append((met[-1],1-team))
            self.finish(now,None)
        elif now-self.owner[0]<=AT_FEET and now-self.active[1]>=STAND:
            seen = [row for row in self.trail if now-row[0]<=STAND+.05]
            if (len(seen)>=PICTURES and sum(row[2] for row in seen)>=SHARE*len(seen)
                    and seen[0][1]-min(row[1] for row in seen)<=GAIN):
                self.finish(now,"tahan")

    def sent_back(self,away):
        return bool(self.active) and away-self.active[2]>=BACK and sum(row[2] for row in self.trail)>=HELD

    def finish(self,now,how):
        active,trail = self.active,list(self.trail)
        self.active = self.taken = None
        self.trail.clear()
        if not active or not how:
            return
        met = [row[0] for row in trail if row[2]]
        # The name on the plate is that of the one in the way until the ball is played; then it is
        # the one nearest to the next man: MEX - ITA, MORENO stood there and GALLARDO came up.
        t = now if how=="rebut" else median_low(at for at in met if at>=met[-1]-STAND)
        team = 1-active[0]
        if not any(i==team and t-at<AGAIN for at,i,_ in self.done[-3:]):
            self.done.append((t,team,how))
            self.fresh.append((t,team))

    def stats(self,end):
        return {**{f"bek_mematikan_{key}_laga":sum(team==i and t<=end for t,team,_ in self.done) for i,key in enumerate("ab")},
                **{f"bek_dilewati_{key}_laga":sum(team==i and t<=end for t,team in self.lost) for i,key in enumerate("ab")}}
