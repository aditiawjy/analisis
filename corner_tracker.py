"""Corner kicks, from the scene the game shows before one is taken.

After a break the picture stands at one end of the pitch, both teams already
wait in front of goal, and the corner of the pitch lies in view. For a corner
on the far side the camera looks across the pitch, which moves the near post
to the bottom of the picture and holds still, unlike in open play. A free kick
from the wing looks the same, but only at a corner a defender stands on the goal
line next to the keeper. The ball itself is seldom found there.
"""
from collections import deque


BREAK = 2.          # seconds without play before it, or a cut
SOON = 4.           # seconds after the break in which the scene has to show
CROWD = 7           # people waiting in front of goal
FEWER = 6           # enough where the camera itself already tells, as they are small there
CLOSE = 3           # of them right at the goal line, the keeper included
LINE = 3.2          # metres; keeper and defender on the goal line at a far corner
STILL = 5.          # pixels the picture may drift while a far corner is waited for
LASTS = .8          # seconds the scene has to stay
AGAIN = 12.         # seconds; the same corner shown once more


class CornerTracker:
    def __init__(self):
        self.done = []          # time, team
        self.waiting = []       # time, side, until the direction is known
        self.last = None        # time of the last picture with play in it
        self.broke = None       # when play started again after a break
        self.scene = deque()    # time, side it looks like a corner on, height of the near post when far, line manned
        self.shown = float("-inf")

    def observe(self,now,view,people,direction,stop=False):
        """people: everybody on the pitch in metres. Returns the team that has a corner, once."""
        found = None
        if direction and self.waiting:
            for t,side in self.waiting:
                if now-t<=300:
                    found = "a" if side==direction else "b"
                    self.done.append((t,found))
            self.waiting.clear()
        if stop:
            self.scene.clear()
            self.last = None
            return found
        if self.last is None or now-self.last>=BREAK:
            self.broke = now
            self.scene.clear()
        self.last = now
        if now-self.shown<AGAIN:
            side,post,_ = corner_side(view,people) if view else (0,None,False)
            if side and post is None:
                self.shown = now        # the corner camera again: still the same one, after a close-up
            return found
        if self.broke is None or now-self.broke>SOON+LASTS+1:
            return found
        side,post,manned = corner_side(view,people) if view else (0,None,False)
        if now-self.broke>SOON and not self.scene:
            return found
        self.scene.append((now,side,post,manned))
        while self.scene and not self.scene[0][1]:
            self.scene.popleft()
        if not self.scene:
            return found
        first,side = self.scene[0][:2]
        good = [row[2:] for row in self.scene if row[1]==side]
        posts = [post for post,_ in good if post is not None]
        if len(good)<.6*len(self.scene) or posts and max(posts)-min(posts)>STILL:
            self.scene.popleft()
        elif len(good)>=3 and now-first>=LASTS and sum(manned for _,manned in good)>=2:
            self.shown = now
            self.scene.clear()
            if not direction:
                self.waiting.append((now,side))
            else:
                found = "a" if side==direction else "b"
                self.done.append((now,found))
        return found

    def stats(self,end):
        return {f"pojok_{key}_laga":sum(t<=end and k==key for t,k in self.done) for key in "ab"}


def corner_side(view,people):
    """Which goal everybody waits at for a corner: 1, -1 or 0.

    For a far corner also the row of the near post, and whether somebody stands
    on the goal line with the keeper. A single picture easily misses one of them.
    """
    nothing = 0,None,False
    if view.field_x==52.5:
        return nothing
    side = 1 if view.field_x>52.5 else -1
    line = 105 if side==1 else 0
    crowd = [abs(x-line) for x,y in people if abs(x-line)<17.5 and 12<y<56]
    if len(crowd)<FEWER or sum(d<=9 for d in crowd)<CLOSE:
        return nothing
    near,far,post = view.row(67.9),view.row(.1),view.row(37.7)
    if near<=360 and 90<=post<=150 and -25<=view.column(line,near)<=665:
        return side,None,True
    if len(crowd)<CROWD:
        return nothing
    # The camera looks to the far side: the near half of the pitch is not in view.
    manned = sum(d<=LINE for d in crowd)>=2
    return (side,post,manned) if 225<=post<=345 and far>=20 and 60<=view.column(line,far)<=580 else nothing
