"""Corner kicks, from the scene the game shows before one is taken.

For a corner on the near side both games use a camera of its own: the whole
end of the pitch is in view, with the corner well inside the picture. In open
play the camera stops earlier, and the corner stays at the edge. So this camera,
with somebody at the corner, is enough. There is often no break before it: PES
fades from one camera to the other.

For a corner on the far side the camera looks across the pitch, which moves the
near post to the bottom of the picture and holds still, unlike in open play.
Attacks and free kicks from the wing look much the same, so it also takes a
break before it or a match clock that stands, both teams waiting in front of
goal, and a defender on the goal line next to the keeper. The ball itself is
seldom found there.
"""
from collections import deque
from math import hypot


BREAK = 2.          # seconds without play before it, or a cut
SOON = 7.           # seconds after the break in which the scene has to show; a player's face may come first
CROWD = 7           # people waiting in front of goal
CLOSE = 3           # of them right at the goal line, the keeper included
INSIDE = 108,185    # pixels from the corner of the pitch to the edge of the picture; in open play 50 at most, after a foul by the flag 107
TOP,WHOLE = 43,222  # the far touchline is this high, and the near one this much lower. A free kick by the flag comes closer
TAKER = 2.4         # body heights from the corner to whoever stands there
FEW = 3             # people in front of goal; packed together and far away, only four or five are found. A foul after a counter: 2
LINE = 3.2          # metres; keeper and defender on the goal line at a far corner
STILL = 5.          # pixels the picture may drift while a far corner is waited for
LASTS = .8          # seconds the scene has to stay
AGAIN = 12.         # seconds; the same corner shown once more
PLAYED,STEP = 3.,(.5,10.)   # metres the ball went in three pictures, and in each step: somebody is playing it
LIES,SPOT,AWAY = .7,1.,8.   # seconds the ball lies within so many metres, that far from the corner: no corner is taken


class CornerTracker:
    def __init__(self):
        self.done = []          # time, team
        self.waiting = []       # time, side, until the direction is known
        self.last = None        # time of the last picture with play in it
        self.broke = None       # when play started again after a break
        self.scene = deque()    # time, side it looks like a far corner on, height of the near post, line manned
        self.camera = deque()   # time, side the camera for near corners shows, or 0
        self.shown = float("-inf")
        self.stopped = False    # a break was seen; joining a match halfway is none
        self.ball = deque(maxlen=3)     # time, place where it was really seen
        self.lies = None        # time, place, times it was seen there
        self.other = False      # while the clock stands: the ball lies ready for something else

    def observe(self,now,view,people,direction,stop=False,ball=None,frozen=False,again=False,feet=(),dead=False):
        """people: everybody on the pitch in metres. Returns the team that has a corner, once.

        feet: column, row and height in pixels of everybody, also of those beside the pitch.
        frozen: the video itself stands still, which says nothing about the match.
        again: it stalls for a moment and shows the last picture once more.
        dead: the match clock stands, so the ball is out of play.
        """
        found = None
        if direction and self.waiting:
            for t,side in self.waiting:
                if now-t<=300:
                    found = "a" if side==direction else "b"
                    self.done.append((t,found))
            self.waiting.clear()
        if stop or frozen:
            self.scene.clear()
            self.camera.clear()
            self.ball.clear()
            self.lies = None
            if not frozen:
                self.last,self.stopped = None,True
            elif self.last is not None:
                self.last = now
            return found
        if again and self.last is not None:
            # No time passes in the match, and the scene does not stay for longer.
            gap,self.last = now-self.last,now
            self.shown += gap
            self.broke = None if self.broke is None else self.broke+gap
            self.scene = deque((t+gap,*rest) for t,*rest in self.scene)
            self.camera = deque((t+gap,side) for t,side in self.camera)
            self.lies = self.lies and (self.lies[0]+gap,*self.lies[1:])
            self.ball = deque(((t+gap,place) for t,place in self.ball),maxlen=self.ball.maxlen)
            return found
        if self.stopped if self.last is None else now-self.last>=BREAK:
            self.broke = now
            self.scene.clear()
            self.camera.clear()
            self.ball.clear()
            self.lies = None
        self.last = now
        near = near_corner(view,people,feet) if view else 0
        if now-self.shown<AGAIN:
            if near:
                self.shown = now        # the corner camera again: still the same one, after a close-up
            return found
        self.camera.append((now,near))
        while self.camera and (not self.camera[0][1] or now-self.camera[0][0]>2*LASTS):
            self.camera.popleft()
        seen = [(t,side) for t,side in self.camera if side]
        if (len(seen)>=max(3,.6*len(self.camera)) and seen[-1][0]-seen[0][0]>=LASTS
                and len({side for _,side in seen})==1):
            return self.given(now,seen[0][1],direction) or found
        self.other = self.other and dead
        soon = self.broke is not None and now-self.broke<=SOON+LASTS+1
        if not soon and (not dead or self.other):
            self.scene.clear()
            return found
        side,post,manned = corner_side(view,people) if view else (0,None,False)
        if view and ball:
            if self.played(now,ball):
                self.scene.clear()      # before a corner the ball lies still
                return found
            if self.elsewhere(now,ball):
                self.scene.clear()      # it lies ready for something else, or a goal was scored
                self.broke,self.other = None,dead
                return found
        if not dead and now-self.broke>SOON and not self.scene:
            return found
        self.scene.append((now,side,post,manned))
        while self.scene and not self.scene[0][1]:
            self.scene.popleft()
        if not self.scene:
            return found
        first,side = self.scene[0][:2]
        good = [row[2:] for row in self.scene if row[1]==side]
        posts = sorted(post for post,_ in good)
        drift = odd = 0
        if len(posts)>=2:               # the camera of a single picture may be read wrongly
            drift = min(posts[-1]-posts[1],posts[-2]-posts[0])
            odd = posts[-1]-posts[0]>STILL
        if len(good)<.6*len(self.scene) or drift>STILL:
            self.scene.popleft()
        elif len(good)-odd>=3 and now-first>=LASTS and sum(manned for _,manned in good)>=2:
            found = self.given(now,side,direction) or found
        return found

    def given(self,now,side,direction):
        """A corner in front of the goal on this side. Returns whose, when that is known."""
        self.shown = now
        self.scene.clear()
        self.camera.clear()
        if not direction:
            self.waiting.append((now,side))
            return None
        team = "a" if side==direction else "b"
        self.done.append((now,team))
        return team

    def elsewhere(self,now,ball):
        """Whether the ball lies still, away from both corners and the penalty spot, which is taken for it at times."""
        x,y = min(ball[0],105-ball[0]),min(ball[1],68-ball[1])
        if hypot(x,y)<AWAY or hypot(x-11,y-34)<2.5:
            self.lies = None
        elif self.lies is None or hypot(ball[0]-self.lies[1][0],ball[1]-self.lies[1][1])>SPOT:
            self.lies = now,ball,1
        else:
            self.lies = *self.lies[:2],self.lies[2]+1
        return self.lies is not None and self.lies[2]>=4 and now-self.lies[0]>=LIES

    def played(self,now,ball):
        """Whether the ball moves over the pitch, seen three times in a row."""
        self.ball.append((now,ball))
        steps = [hypot(q[1][0]-p[1][0],q[1][1]-p[1][1]) for p,q in zip(self.ball,list(self.ball)[1:])]
        return len(steps)==2 and now-self.ball[0][0]<=1. and all(STEP[0]<=s<=STEP[1] for s in steps) and sum(steps)>=PLAYED

    def stats(self,end):
        return {f"pojok_{key}_laga":sum(t<=end and k==key for t,k in self.done) for key in "ab"}


def near_corner(view,people,feet):
    """Which goal the camera for near corners shows, with somebody at the corner: 1, -1 or 0."""
    if view.field_x==52.5:
        return 0
    side = 1 if view.field_x>52.5 else -1
    line = 105 if side==1 else 0
    near,far = view.row(67.9),view.row(.1)
    corner = view.column(line,near)
    if not (INSIDE[0]<=(640-corner if side==1 else corner)<=INSIDE[1] and near<=335 and far<=TOP and near-far>=WHOLE):
        return 0
    waiting = sum(abs(x-line)<17.5 and 12<y<56 for x,y in people)>=FEW
    return side if waiting and any(hypot(x-corner,y-near)<=TAKER*h for x,y,h in feet) else 0


def corner_side(view,people):
    """Which goal everybody waits at for a far corner: 1, -1 or 0.

    Also the row of the near post, and whether somebody stands on the goal line
    with the keeper. A single picture easily misses one of them.
    """
    nothing = 0,None,False
    if view.field_x==52.5:
        return nothing
    side = 1 if view.field_x>52.5 else -1
    line = 105 if side==1 else 0
    crowd = [abs(x-line) for x,y in people if abs(x-line)<17.5 and 12<y<56]
    if len(crowd)<CROWD or sum(d<=9 for d in crowd)<CLOSE:
        return nothing
    far,post = view.row(.1),view.row(37.7)
    # The camera looks to the far side: the near half of the pitch is not in view.
    manned = sum(d<=LINE for d in crowd)>=2
    return (side,post,manned) if 225<=post<=345 and far>=20 and 60<=view.column(line,far)<=580 else nothing
