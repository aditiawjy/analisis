"""Free kicks within reach of the goal.

After the whistle the broadcast shows something else for a while. Then the ball
lies still, one attacker stands by it and every defender keeps his distance.
Measured on 30 December 2026 in LIV - ASM: three free kicks came 0.1 to 1.3
seconds after a break of 10 to 16 seconds, with the nearest defender at 9 to 10
metres. Of some fifty other moments with a ball lying there none had all of it.
A free kick taken at once, without a break, is not recognised.
"""
from math import hypot
from statistics import median

from possession_tracker import relative

BREAK = 3.          # seconds the broadcast was away
SOON = 2.5          # seconds of play after it in which the ball lies there
LAID = .6           # seconds it lies still
STILL = 1.5         # metres; the map of the pitch drifts a little
GAP = 1.5           # seconds the ball may be out of sight meanwhile
PICTURES = 4
REACH = 40.         # metres to the goal
NEAR = 32.          # from here it is a chance worth a signal
KEPT_OFF = 7.       # metres to the nearest defender
TAKER = 5.          # metres to the nearest attacker
LINE = 3.           # metres from the touchline: a throw-in
DEEP = 5.           # metres from the goal line: a corner
SPOT = 2.5          # metres around the penalty spot
DIRECT = 1.8        # seconds from the kick to a shot that is the kick itself
ACROSS = 20.        # metres beside the goal; from further out it is a cross
AFTER = 10.         # seconds in which a chance still comes from it


class FreeKicks:
    def __init__(self):
        self.done = []          # time the ball last lay there, attacking team "a" or "b", metres to the goal, metres beside its middle
        self.fresh = None       # one just recognised: time, team 0 or 1, metres
        self.away = None        # the break going on: first and last time
        self.clear()

    def clear(self):
        self.since = None       # when play went on after a long enough break
        self.laid = None        # first and last time, x, y, distances to attackers and to defenders
        self.counted = False

    def observe(self,now,ball,players,direction,stop=False):
        """ball and players (team, x, y) in metres; direction: +1 when team 0 attacks to the right, None while unsure."""
        if stop:
            self.away = (self.away[0] if self.away else now),now
            self.clear()
            return
        if self.away:
            if self.away[1]-self.away[0]>=BREAK:
                self.since = now
            self.away = None
        if self.since is None or not direction or ball is None:
            return
        laid = self.laid
        if laid is None or now-laid[1]>GAP or hypot(ball[0]-laid[2],ball[1]-laid[3])>STILL:
            if self.counted or now-self.since>SOON:
                self.clear()            # kicked, or play simply went on
                return
            laid = self.laid = [now,now,*ball,[],[]]
        laid[1] = now
        team = 0 if relative(ball[0],direction)>52.5 else 1
        for rows,wanted in ((laid[4],team),(laid[5],1-team)):
            near = min((hypot(x-ball[0],y-ball[1]) for i,x,y in players if i==wanted),default=None)
            if near is not None:
                rows.append(near)
        depth,across = 105-relative(laid[2],direction if team==0 else -direction),abs(laid[3]-34)
        far = hypot(depth,across)
        if self.counted:
            self.done[-1] = now,*self.done[-1][1:]
        elif (now-laid[0]>=LAID and min(map(len,laid[4:]))>=PICTURES and median(laid[4])<=TAKER and median(laid[5])>=KEPT_OFF
                and far<=REACH and depth>DEEP and across<34-LINE and hypot(depth-11,across)>SPOT):
            self.counted = True
            self.done.append((now,"ab"[team],round(far,1),round(across,1)))
            self.fresh = now,team,far

    def before(self,t,key):
        """What a shot of this team at t owes to a free kick: "TENDANGAN BEBAS", "UMPAN TENDANGAN BEBAS" or nothing."""
        for kicked,team,_,across in reversed(self.done):
            if team==key and -.5<=t-kicked<=AFTER:
                return "TENDANGAN BEBAS" if t-kicked<=DIRECT and across<=ACROSS else "UMPAN TENDANGAN BEBAS"
        return ""

    def stats(self,end):
        return {f"tendangan_bebas_{key}_laga":sum(k==key and t<=end for t,k,*_ in self.done) for key in "ab"}


def free_kick_text(free,goals,names):
    """How many each team had within reach of the goal, and the goals from them. goals: GoalStory.goals."""
    parts = []
    for key in "ab":
        count = sum(row[1]==key for row in free.done)
        scored = sum(k==key and bool(story) and "TENDANGAN BEBAS" in story["jenis"] for _,k,story in goals)
        if count or scored:
            parts.append(f"{names[key]} {max(count,scored)}x"+(f" ({scored} gol)" if scored else ""))
    return "TENDANGAN BEBAS DEKAT GAWANG:  "+"   |   ".join(parts) if parts else ""
