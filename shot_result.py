"""What became of each shot: a goal, caught, parried, off target, or not clear.

Only the scoreboard proves a goal. The rest is read from the ball in the
seconds after the shot. It is often hidden then, so "tak_jelas" is a normal
answer and better than a guess. In the game a ball that flew past the goal
bounces off a wall behind it and lies in front of the goal a second later, so
only a ball that was followed all the way can have been parried. A caught ball
is hidden in the keeper's arms; it shows when he throws or kicks it out.

Most unclear shots, 85 of 111 in the logs, were followed by a replay. How play
starts again then tells what the ball did, also when the names of the players
cannot be read.
"""
from collections import deque
from math import atan2, degrees, hypot

from shot_tracker import FASTEST, GOAL, ShotTracker


KINDS = ("gol","ditangkap","ditepis","mental","melenceng","tak_jelas")
WORDS = {"gol":"gol","ditangkap":"ditangkap kiper","ditepis":"ditepis kiper",
         "mental":"mental (kiper, bek, atau tiang)","melenceng":"melenceng","tak_jelas":"belum jelas"}
WATCH = 4.          # seconds after the shot that still belong to it
GAP = .5            # seconds out of sight after which nobody knows what happened to the ball
RELEASE = 10.       # seconds within which a keeper has thrown the ball out again
CARRIED = 1.8       # seconds hidden in his arms; the wall gives a ball back sooner
THROWN = 8.         # metres it then travels away from the goal
HOLD = 1.           # seconds the ball stays with him before it counts as caught
POSTS = 3.66
BOX = 16.5
RESTART = 60.       # seconds after a shot in which the restart still belongs to it
RUNNING = 12.       # seconds of play without a break after which the shot is history
CUT = .5            # seconds; a shorter halt is a flicker, a longer one may hide that the ball went out
HALT = 3.           # seconds that play stands still before it counts as a break; one picture is no break
STILL = 3.          # seconds out of sight after which a ball on the very same spot was lying there all along
# Where the ball was first seen at the goal line. In the logs of 30 and 31 December all six known shots that came there
# beside the goal, with play stopped SOON after and no corner, were wide. Without the halt only two of six were.
ARRIVES = 3.5,.2,2.6    # metres from the goal line, and seconds after the shot
FAR,BESIDE = 26.,39.    # metres from the far touchline; a ball in the air appears further away than it is
SOON = 6.           # seconds
LYING = 1.          # seconds the ball lies in the goal area before a goal kick
# After a replay the game shows the goal kick with the ball laid on one of two spots, 4.9 metres out and 31 or 35.5
# metres across, and it is taken before a second has passed.
SPOT = 4.4,5.6,29.5,37.     # metres from the goal line, and across the pitch
BRIEF,AT_ONCE = .5,1.5      # seconds it lies there, and seconds of play since the break
AREA = 3.5,7.5,10.5 # metres from the goal line, and beside the middle, where it is laid for one
DOWN = 2.5          # seconds after the shot in which a keeper who went to ground did so for it
TOUCH = 2.          # seconds after the shot in which the keeper stops it
AWAY = 20.          # metres from the goal line; seen out there the ball is in play again
CLEARED = 25.       # metres per second at most from the keeper to there, or it is a wrong find
SLOWED,BENT = .7,25.   # share of its speed left, and degrees it turned, after the keeper touched the ball
LAST = 6.           # metres from the goal line; seen that close and on its way in, only the keeper is left
HIGH = 8.5          # a ball as high as the bar appears this much further away


class ShotResults:
    def __init__(self):
        self.results = {}    # (time, team) of a shot: kind
        self.active = None   # (time, team), side
        self.checked = False # its first seconds gave no answer; wait for a throw
        self.told = None     # when the last result was known, team, kind
        self.named = set()   # shots whose result the keeper's name plate gave
        self.count = 0       # how many of the shots were taken in
        self.path = deque()      # time, ball in metres
        self.hands = deque()     # times at which the ball was at the keeper's body
        self.released = deque()  # times at which it was there or just next to him
        self.falls = deque()     # times at which a keeper lay near his goal, and its side
        self.reached = False     # whether the ball was at the keeper's body after the unclear shot
        self.aimed = False       # whether that shot was last seen on its way in, next to the keeper
        self.pending = None      # an unclear shot whose restart may tell: (time, team), side
        self.broke = False       # whether play has stood still after it
        self.cut = False         # whether it was out of sight for a moment since then
        self.halted = None       # since when it stands still now
        self.last = None         # the last picture, and the last one of a halt
        self.played = 0.         # seconds of play since the shot or the last break
        self.ended = None        # how long after that shot play first stood still
        self.line = None         # where that shot was first seen at the goal line, across the pitch
        self.laid = []           # the ball lying in the goal area: time, x, y, at the keeper

    def observe(self,now,point,held,shots,direction,stop=False,beside=False):
        """point is the ball in metres or None; held: it is at the keeper's body.

        beside: near enough to have just left his hands.

        shots is ShotTracker.done.
        """
        while self.path and now-self.path[0][0]>RELEASE+4:
            self.path.popleft()
        for times in (self.hands,self.released):
            while times and now-times[0]>RELEASE+4:
                times.popleft()
        if not stop and point is not None:
            self.path.append((now,*point))
            if held:
                self.hands.append(now)
            if held or beside:
                self.released.append(now)
        new,self.count = shots[self.count:],len(shots)
        for t,key,_ in new:
            if (t,key) in self.results:
                continue
            self.close(now)
            self.results[t,key] = "tak_jelas"
            self.checked = False
            self.give_up()
            if direction and now-t<=WATCH+4:
                self.active = (t,key),direction if key=="a" else -direction
        self.restart(now,point,held,stop)
        if not self.active:
            return
        (start,_),side = self.active
        if stop or now-start>RELEASE:
            shot = self.active[0]
            self.close(now)
            if not stop and self.results[shot]=="tak_jelas" and (kind:=self.played_on(start,side)):
                self.settle(kind,now)
        elif now-start>WATCH and not self.checked:
            self.checked = True
            if self.judge(start,side)!="tak_jelas":
                self.close(now)
        elif self.checked and point is not None and self.thrown_out(start,side):
            self.close(now)

    def close(self,now):
        if self.active:
            shot,side = self.active
            self.active = None
            if self.results[shot]!="gol" and shot not in self.named:
                self.results[shot] = self.judge(shot[0],side)
                self.told = now,shot[1],self.results[shot]
            if self.results[shot]=="tak_jelas":
                self.reached = any(shot[0]<=t<=shot[0]+DOWN for t in self.hands)
                self.aimed = self.on_its_way(shot[0],side)
                self.line,self.ended = self.at_line(shot[0],side),None
                self.pending,self.broke,self.cut,self.halted,self.last,self.played,self.laid = (shot,side),False,False,None,(now,None),0.,[]

    def restart(self,now,point,held,stop):
        """The ball lies in the goal area after a break: a goal kick, so the shot went out.

        Without any break nothing went in or out: somebody stopped it. In the logs of 29 and 30 December
        play went on for 12 seconds after 35 shots known as saved, 3 as wide and 1 goal; here it takes longer.
        """
        if not self.pending:
            return
        shot,side = self.pending
        if self.results.get(shot)!="tak_jelas" or now-shot[0]>RESTART:
            self.give_up()
            return
        before,halt = self.last
        self.last = now,now if stop else halt
        self.cut = self.cut or now-before>3*CUT
        if stop:
            self.halted = now if self.halted is None else self.halted
            self.cut = self.cut or now-self.halted>=CUT
            if now-self.halted>=HALT:
                self.laid = []
                if not self.broke:
                    self.ended = self.halted-shot[0]
                self.broke,self.played = True,0.
        else:
            if halt is None or now-halt>1:      # a glimpse of the pitch between two replays is no play
                self.halted = None
            self.played += min(1.,now-before)
            if self.played>RUNNING:
                if not self.cut:
                    self.results[shot] = "mental"
                self.give_up()
            elif point is not None:
                near,far,beside = AREA
                if not near<=ShotTracker.depth(point[0],side)<=far or abs(point[1]-GOAL)>beside:
                    self.laid = []
                    return
                if self.laid and hypot(point[0]-self.laid[0][1],point[1]-self.laid[0][2])>.7 or self.laid and now-self.laid[-1][0]>STILL:
                    self.laid = []
                self.laid.append((now,*point,held))
                # In the keeper's arms it may be just as still.
                low,high,left,right = SPOT
                spot = (self.broke and self.played<=AT_ONCE and left<=point[1]<=right
                        and low<=ShotTracker.depth(point[0],side)<=high)
                if (now-self.laid[0][0]>=(BRIEF if spot else LYING) and len(self.laid)>=5
                        and 2*sum(row[3] for row in self.laid)<len(self.laid)):
                    if self.broke:
                        self.settle("melenceng",now)
                    else:
                        self.give_up()          # perhaps a goal kick at once, perhaps not

    def give_up(self):
        """Nothing better will come: where the ball was seen at the goal line decides, or the shot stays unclear."""
        if not self.pending:
            return
        shot,self.pending = self.pending[0],None
        if self.results.get(shot)=="tak_jelas" and self.ended is not None and self.ended<=SOON and self.line is not None and not FAR<=self.line<=BESIDE:
            self.results[shot] = "melenceng"

    def at_line(self,start,side):
        """Where the ball was across the pitch when first seen at the goal line, however long it was hidden before."""
        deep,soon,late = ARRIVES
        return next((y for t,d,y in self.flight(start,side,late) if t-start>=soon and d<=deep),None)

    def fell(self,now,side):
        """The keeper is stretched out near the goal on this side."""
        self.falls.append((now,side))
        while now-self.falls[0][0]>RESTART+DOWN:
            self.falls.popleft()

    def corner(self,t,key,now):
        """A corner for the side that shot: the ball was turned away.

        By the keeper if he dived for it; otherwise nobody saw by whom.
        """
        if (self.pending and self.pending[0][1]==key and self.results.get(self.pending[0])=="tak_jelas"
                and 0<t-self.pending[0][0]<=RESTART):
            (start,_),side = self.pending
            # One picture of him on the ground is not enough by itself.
            down = sum(start<=at<=start+DOWN and s==side for at,s in self.falls)
            self.settle("ditepis" if self.aimed or down and down+self.reached>=2 else "mental",now)

    def settle(self,kind,now):
        shot,self.pending = self.pending[0],None
        self.results[shot] = kind
        self.told = now,shot[1],kind

    def from_plate(self,shot,kind,now):
        """The game itself showed what the keeper did; only a goal on the board beats that."""
        if self.results.get(shot)=="gol" or shot in self.named and self.results.get(shot)==kind:
            return
        # Seen touching the keeper is more than a corner alone can tell.
        if kind=="mental" and self.results.get(shot)=="ditepis":
            return
        self.results[shot] = kind
        self.named.add(shot)
        self.told = now,shot[1],kind

    def scored(self,t,key,shots,now):
        """The board shows a goal: it belongs to the latest shot of that team before it."""
        self.give_up()          # the kick-off follows, so no restart belongs to an earlier shot
        near = [stamp for stamp,k,_ in shots if k==key and -15<=stamp-t<=5]
        if near:
            self.results[max(near),key] = "gol"
            self.told = now,key,"gol"

    def judge(self,start,side):
        path = self.flight(start,side,WATCH)
        if len(path)<2:
            return "tak_jelas"
        if self.caught(path):
            return "ditangkap"
        end = next((i for i in range(1,len(path)) if path[i][0]-path[i-1][0]>GAP),len(path))
        near = min(range(end),key=lambda i:path[i][1])
        if self.turned(path):
            return "ditepis"
        if self.wide(path[:end],near):
            return "melenceng"
        if self.rebound(path[:end],near):
            touched = any(abs(t-path[near][0])<=.25 for t in self.hands)
            return "ditepis" if touched else "mental"
        return "ditangkap" if self.thrown_out(start,side) else "tak_jelas"

    def flight(self,start,side,seconds,lone=True):
        """Time, distance from the goal line and width of the ball after a shot.

        lone: keep single sightings with nothing around them, such as a spot on the grass.
        """
        depth = ShotTracker.depth
        ball = [(t,depth(x,side),y) for t,x,y in self.path if start-.05<=t<=start+seconds]
        if not lone:
            ball = [p for i,p in enumerate(ball) if i==0 or any(
                0<=j<len(ball) and abs(ball[j][0]-p[0])<=GAP for j in (i-1,i+1))]
        # Leaps nobody can kick are wrong finds, or the map slipped to the other half.
        path = []
        for p in ball:
            if p[1]>45 or path and hypot(p[1]-path[-1][1],p[2]-path[-1][2])>FASTEST*(p[0]-path[-1][0])+3:
                continue
            path.append(p)
        return path

    def thrown_out(self,start,side):
        """Hidden for a while, back at the keeper, and then far away from the goal."""
        path = self.flight(start,side,RELEASE,lone=False)
        i = next((i for i in range(1,len(path)) if path[i][0]-path[i-1][0]>GAP),None)
        if i is None or path[i][0]-path[i-1][0]<CARRIED or path[i][1]>BOX or path[i][0] not in self.released:
            return False
        away = next((p for p in path[i+1:] if p[0]-path[i][0]<=3 and p[1]-path[i][1]>=THROWN),None)
        return away is not None and not self.lay_still([p for p in path if p[0]<=away[0]])

    def played_on(self,start,side):
        """The keeper had the ball, and play simply went on: no goal, no goal kick, so he stopped it.

        Only asked after ten seconds without a break.
        """
        ball = [(t,ShotTracker.depth(x,side),y) for t,x,y in self.path if t>=start]
        touch = next((p for p in ball if p[0] in self.hands and p[1]<=BOX/2 and p[0]-start<=TOUCH),None)
        if touch is None:
            return None
        # Two sightings that belong together; a single one is often a spot on the grass.
        after = [a for a,b in zip(ball,ball[1:]) if a[0]>touch[0] and b[0]-a[0]<=GAP and hypot(b[1]-a[1],b[2]-a[2])<=6]
        back = next((p for p in after if p[1]>=AWAY
                     and hypot(p[1]-touch[1],p[2]-touch[2])<=CLEARED*(p[0]-touch[0])),None)
        if back is None or self.lay_still([p for p in ball if touch[0]<p[0]<back[0] and p[1]<=BOX]):
            return None
        held = max(p[0] for p in ball if p[0] in self.hands and p[0]<back[0])
        seen = min(p[0] for p in after if p[0]>held)
        return "ditangkap" if held-touch[0]>=HOLD or seen-held>=CARRIED else "ditepis"

    def lay_still(self,path):
        """On the grass for a goal kick: the shot went out, nobody caught it."""
        first = None
        for p in path:
            if p[0] in self.hands or first is None or hypot(p[1]-first[1],p[2]-first[2])>.7:
                first = None if p[0] in self.hands else p
            elif p[0]-first[0]>=.5:
                return True
        return False

    def caught(self,path):
        """The ball stays with the keeper instead of only passing him."""
        held = []
        for t,d,_ in path:
            if d<=BOX and t in self.hands:
                held.append(t)
                if len(held)>=3 and t-held[0]>=HOLD:
                    return True
            else:
                held.clear()
        return False

    def turned(self,path):
        """The ball left the keeper slower and in another direction, still on the pitch.

        BAR - RSO, 46:36, and LEI - MUN, 56:17: both were tipped round the post.
        """
        i = next((i for i,p in enumerate(path) if i and p[0] in self.hands and p[1]<=BOX/2 and p[0]-path[0][0]<=TOUCH),None)
        if i is None:
            return False
        came = next(p for p in path[:i] if path[i][0]-p[0]<=GAP+.2) if path[i][0]-path[i-1][0]<=GAP else None
        after = [p for p in path[i+1:] if p[0]-path[i][0]<=1.2 and p[1]>=0]
        if came is None or len(after)<3 or after[0][0]-path[i][0]>.8 or after[-1][0]-after[0][0]<.25:
            return False
        speed = lambda a,b:((b[1]-a[1])/(b[0]-a[0]),(b[2]-a[2])/(b[0]-a[0]))
        old,new = speed(came,path[i]),speed(after[0],after[-1])
        bend = abs((degrees(atan2(new[1],new[0])-atan2(old[1],old[0]))+180)%360-180)
        return hypot(*old)>=8 and 2<=hypot(*new)<=SLOWED*hypot(*old) and bend>=BENT

    def on_its_way(self,start,side):
        """Last seen beside the keeper and heading between the posts.

        BAR - RSO, 52:38: two pictures later it was hidden behind him, and a corner followed.
        """
        ball = [(t,ShotTracker.depth(x,side),y) for t,x,y in self.path if start-.35<=t<=start+TOUCH]
        ball = [p for p in ball if ball[-1][0]-p[0]<=GAP]
        if len(ball)<3 or ball[-1][0] not in self.released or not 0<ball[-1][1]<=LAST:
            return False
        (_,far,y),(_,d,v) = ball[0],ball[-1]
        return far-d>=2 and abs(v+(v-y)*d/(far-d)-GOAL)<=POSTS

    @staticmethod
    def rebound(path,near):
        """It came to the goal and went back into play, in at least two pictures."""
        d = path[near][1]
        if d>8 or abs(path[near][2]-GOAL)>12:
            return False
        after = [p for p in path[near+1:] if p[1]-d>=2.5 or p[1]>=1 and abs(p[2]-path[near][2])>=6]
        return len(after)>=2

    @staticmethod
    def wide(path,near):
        """Its last stretch leads past the post, with room for a ball in the air."""
        if near<1:
            return False
        (t,far,y),(now,d,v) = path[near-1],path[near]
        gain = far-d
        if d>4 or gain<1.5:
            return False
        across = v+(v-y)*d/gain
        return across<GOAL-POSTS-HIGH or across>GOAL+POSTS+1

    def latest(self,now):
        """Team and result in words while it is news, or None."""
        if not self.told or not 0<=now-self.told[0]<=10 or self.told[2]=="tak_jelas":
            return None
        return self.told[1],WORDS[self.told[2]]

    def stats(self,end,shots):
        """Counts for the whole match; every shot has exactly one result."""
        total = {f"tembakan_{kind}_{key}_laga":0 for key in "ab" for kind in KINDS}
        for t,key,_ in shots:
            if t<=end:
                total[f"tembakan_{self.results.get((t,key),'tak_jelas')}_{key}_laga"] += 1
        for key in "ab":
            total[f"tembakan_tepat_{key}_laga"] = on_target(total,key)[0]
        return total


def on_target(stats,key):
    """Shots that would have gone in without the keeper, goals included, and those off target."""
    count = lambda kind:stats[f"tembakan_{kind}_{key}_laga"]
    return sum(map(count,("gol","ditangkap","ditepis"))),count("melenceng")


def result_text(stats,key):
    """The results of one team's shots in words, the unclear ones last."""
    parts = [f"{stats[f'tembakan_{kind}_{key}_laga']} {WORDS[kind]}"
             for kind in KINDS if stats[f"tembakan_{kind}_{key}_laga"]]
    return ", ".join(parts) or "belum ada tembakan"


def find_keeper(view,rows):
    """The person on the goal side of everyone else, or None.

    The shirt colour does not matter: rows are all people on the pitch.
    """
    side = 1 if view.field_x>52.5 else -1
    feet = []
    for row in rows:
        foot = view.ground(row[0],row[1]+.46*row[3])
        if foot:
            depth = ShotTracker.depth(float(foot[0]),side)
            if -1.5<=depth<=16.5 and abs(foot[1]-GOAL)<=12:
                feet.append((depth,row))
    feet.sort(key=lambda p:p[0])
    if not feet or len(feet)>1 and feet[1][0]-feet[0][0]<1:
        return None
    return feet[0][1]


class LastView:
    """The pitch as last recognised, carried along with the camera for a moment.

    The lines are easily lost just as a shot is saved: players and the goal
    cover them and the camera turns.
    """
    LONGEST = .5

    def __init__(self):
        self.view = None
        self.time = float("-inf")
        self.moved = 0.,0.

    def update(self,now,view,shift):
        """The present view, or the carried one, or None. shift: camera movement since the last picture."""
        if view:
            self.view,self.time,self.moved = view,now,(0.,0.)
            return view
        if self.view is None or shift is None or not 0<=now-self.time<=self.LONGEST:
            self.view = None
            return None
        self.moved = self.moved[0]+float(shift[0]),self.moved[1]+float(shift[1])
        return self

    @property
    def field_x(self):
        return self.view.field_x

    def ground(self,x,y):
        return self.view.ground(x-self.moved[0],y-self.moved[1])


def keeper_down(view,lying,rows):
    """The keeper is stretched out near his goal, with nobody behind him.

    A defender who slides in has his keeper standing behind him.
    """
    side = 1 if view.field_x>52.5 else -1
    def place(row,share):
        foot = view.ground(row[0],row[1]+share*row[3])
        return foot and (ShotTracker.depth(float(foot[0]),side),float(foot[1]))
    down = [p for row in lying if (p:=place(row,.4)) and -1.5<=p[0]<=9.5 and abs(p[1]-GOAL)<=10]
    if not down:
        return False
    depth,y = min(down)
    return not any((p:=place(row,.46)) and -1.5<=p[0]<depth and abs(p[1]-GOAL)<=12
                   and hypot(p[0]-depth,p[1]-y)>2.5 for row in rows)


def beside(ball,row):
    """In front of him or above, where a throw is first seen; not on the ground behind."""
    x,y,w,h = row[:4]
    return abs(ball[0]-x)<=2.5*h and -1.7*h<=ball[1]-y<=.6*h


def at_body(ball,row):
    """The ball lies on this person or within the reach of the arms."""
    x,y,w,h = row[:4]
    return abs(ball[0]-x)<=.7*h and -.9*h<=ball[1]-y<=.6*h
