"""Attackers who run past one defender after another with the ball at their feet.

duels.py looks at the defence as a whole: whether the one in the way was beaten
and nobody else was left in front. Here every defender is followed by himself
during one run with the ball, so that going past two or three of them counts as
such. Only what was seen clearly counts, so the numbers are a lower bound. A
short pass may look the same; player_form.py only believes it when one name was
up all the time.

30 December 2026 to 1 January 2027, twelve matches: 6 runs, 2 of them past two men.
Each limit was loosened in turn and the runs that came with it were looked at in
the pictures: of 14 more only 3 or so were real. Following the men while the ball
is out of sight lost KUDUS, who did beat PALHINHA (POR - GHA, 23 December, 59:45).
"""
from math import hypot


CLOSE = 4.5         # metres from the ball to a defender who stands in the way
AHEAD = 1.          # metres he must be nearer to the goal than the ball
ASIDE = 2.          # metres he may stand beside the straight way to the goal
MET = 1             # pictures in which he was in the way
BEHIND = .5         # metres he is further from the goal than the one with the ball afterwards
PAST = 2            # pictures in which that is so
FEET = 2.5          # metres from the ball to the one who has it
NEAR = 8.           # metres from the ball in which he still is then; otherwise somebody else may be meant
GAIN = 2.           # metres the ball came nearer to the goal since he was in the way
STEP = 5.           # metres between two touches of a run; more than that is a pass
TOUCH = 1.5         # seconds between them
STRIDE,SLACK = 9.,1.5       # metres a second, and metres of error, in which a man is the same one in the next picture
GONE = 1.5          # seconds out of sight after which he is not followed any more
FASTEST,LEEWAY = 32.,2.     # of the ball; beyond this the map of the pitch has jumped


class Dribbles:
    def __init__(self):
        self.done = []      # start, time the last one was beaten, attacking team, how many
        self.fresh = []     # the same, until the name is found
        self.clear()

    def clear(self):
        """Nothing is joined across a pause or a change of direction."""
        self.owner = None   # time, team, ball at the last touch
        self.began = None
        self.men = []       # [time, x, y, pictures in the way, metres to the goal of the ball then, beaten, pictures behind]
        self.beaten = []    # when each was beaten
        self.last = None

    def finish(self):
        if self.beaten:
            run = self.began,self.beaten[-1],self.owner[1],len(self.beaten)
            self.done.append(run)
            self.fresh.append(run)
        self.clear()

    def follow(self,now,rivals):
        """The same men as in the picture before, each the nearest one within reach."""
        pairs = sorted((hypot(x-m[1],y-m[2]),k,n) for k,m in enumerate(self.men) for n,(x,y) in enumerate(rivals)
                       if hypot(x-m[1],y-m[2])<=STRIDE*(now-m[0])+SLACK)
        used,taken = set(),set()
        for _,k,n in pairs:
            if k not in used and n not in taken:
                used.add(k)
                taken.add(n)
                self.men[k][:3] = now,*rivals[n]
        self.men = [m for m in self.men if now-m[0]<=GONE]
        self.men += [[now,x,y,0,0.,False,0] for n,(x,y) in enumerate(rivals) if n not in taken]

    def observe(self,now,touch,ball,players,direction,stop=False):
        """ball and players (team, x, y) in metres; direction: +1 when team 0 attacks to the right, None while unsure."""
        if stop or not direction:
            self.finish()
            return
        if self.owner and now-self.owner[0]>TOUCH:
            self.finish()
        if ball is None:
            return
        if self.last and hypot(ball[0]-self.last[1][0],ball[1]-self.last[1][1])>FASTEST*(now-self.last[0])+LEEWAY:
            self.finish()
        if self.owner and (touch not in (None,self.owner[1]) or hypot(ball[0]-self.owner[2][0],ball[1]-self.owner[2][1])>STEP):
            self.finish()
        if touch is not None:
            self.owner = now,touch,ball
            self.began = now if self.began is None else self.began
        if not self.owner:
            return
        self.last = now,ball
        team = self.owner[1]
        goal = 105. if (direction if team==0 else -direction)==1 else 0.
        away = hypot(goal-ball[0],34-ball[1])
        # MEX - SCO, 27 December 2026, 86:42: ARMSTRONG shot past ALVAREZ, who was still in front of him.
        runner = min(((hypot(x-ball[0],y-ball[1]),hypot(goal-x,34-y)) for i,x,y in players if i==team),default=None)
        runner = runner[1] if runner and runner[0]<=FEET else None
        self.follow(now,[(x,y) for i,x,y in players if i!=team])
        for m in self.men:
            if m[0]!=now or m[5]:
                continue
            gap,lead = hypot(m[1]-ball[0],m[2]-ball[1]),away-hypot(goal-m[1],34-m[2])
            # BEL - ESP and WAL - BEL: men who ran along beside DE BRUYNE and MOORE were no obstacle.
            aside = abs((m[1]-ball[0])*(34-ball[1])-(m[2]-ball[1])*(goal-ball[0]))/max(away,.1)
            if gap<=CLOSE and lead>=AHEAD and aside<=ASIDE:
                m[3] += 1
                m[4] = away
                m[6] = 0
            elif m[3]>=MET and runner is not None and hypot(goal-m[1],34-m[2])-runner>=BEHIND and gap<=NEAR and m[4]-away>=GAIN:
                m[6] += 1
                if m[6]>=PAST:
                    m[5] = True
                    self.beaten.append(now)
