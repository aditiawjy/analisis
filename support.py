"""How many players a team sends forward in an attack.

The game shows no positions, so a defender who joins is not known by himself. But of the ten
outfield players four are usually defenders: with seven or more up front some of them are there.
The camera follows the ball, so whoever stays behind is mostly out of the picture and is not counted.
"""
from collections import deque
from math import hypot
from statistics import mean, median

FRONT = 70.         # metres from the own goal line: the ball is up front, 35 m from goal
JOINED = 65.        # and who is beyond this has come along
BACK = 58.          # the ball is out again
GAP = 2.5           # seconds without a sight of the ball that end an attack
LONG = 1.           # seconds an attack must last
SEEN = 4            # pictures that show it
NEAR = 3.           # metres; nearer than this somebody has the ball
LOST = 1.           # seconds the other side has the ball before the attack is over
MANY,FEW = 7,3


class Support:
    def __init__(self):
        self.done = []          # time, team (0 or 1), players up front
        self.open = None        # team, start, last picture with the ball theirs, players up front in each of those
        self.ball = None        # whose ball it is, since when, last seen with it

    def close(self):
        if self.open:
            team,start,last,counts = self.open
            if last-start>=LONG and len(counts)>=SEEN:
                self.done.append((last,team,round(median(counts))))
        self.open = None

    def observe(self,now,ball,players,way,stop=False):
        """ball and players (team, x, y, ...) in metres; way: +1 when team 0 attacks to the right, None while unsure."""
        if stop or not way or self.open and now-self.open[2]>GAP:
            self.close()
        if stop or not way:
            self.ball = None
        if stop or not way or ball is None or not players:
            return
        forward = lambda team,x:x if (way==1)==(team==0) else 105-x
        team = 0 if forward(0,ball[0])>=52.5 else 1
        depth = forward(team,ball[0])
        if self.open and (self.open[0]!=team or depth<BACK):
            self.close()
        if depth<FRONT:
            return
        nearest,owner = min((hypot(x-ball[0],y-ball[1]),i) for i,x,y,*_ in players)
        if nearest<=NEAR:
            self.ball = owner,self.ball[1] if self.ball and self.ball[0]==owner else now,now
        elif self.ball and now-self.ball[2]>GAP:
            self.ball = None
        if self.ball is None or self.ball[0]!=team:
            # A defender may lose the ball again at once; when he keeps it, they are playing it out.
            if self.ball and now-self.ball[1]>=LOST:
                self.close()
            return
        self.open = self.open or [team,now,now,[]]
        self.open[2] = now
        self.open[3].append(sum(i==team and forward(team,x)>=JOINED for i,x,_,*_ in players))

    def stats(self,end):
        found = {}
        for team,key in enumerate("ab"):
            counts = [n for t,i,n in self.done if i==team and t<=end]
            recent = [n for t,i,n in self.done if i==team and end-60<t<=end]
            found[f"serangan_dihitung_{key}_laga"] = len(counts)
            found[f"ikut_naik_{key}_laga"] = round(mean(counts),1) if counts else ""
            found[f"ikut_naik_{key}_60s"] = round(mean(recent),1) if recent else ""
            found[f"naik_ramai_{key}_laga"] = sum(n>=MANY for n in counts)
        return found


def support_text(stats,names,least=3):
    """names: of team a and team b."""
    parts = []
    for key,name in zip("ab",names):
        n = stats[f"serangan_dihitung_{key}_laga"]
        if n>=least:
            much = stats[f"ikut_naik_{key}_laga"]
            word = "banyak yang naik" if much>=MANY-1.5 else "sedikit yang naik" if much<=FEW else "sedang"
            parts.append(f"{name} rata-rata {str(much).replace('.',',')} orang ({word}, {n} serangan)")
    return "IKUT MENYERANG:  "+"   |   ".join(parts) if parts else ""
