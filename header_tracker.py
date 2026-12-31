"""Headers: a quick ball that changes direction at a head, with no foot near it.

A ball rolling behind a player also appears at head height in the picture, so
closeness to a head alone never counts.
"""
from collections import deque
from math import atan2, degrees, hypot


HEAD,FOOT = .42,.46     # from the middle of the player, in player heights
REACH = .6              # how far the turn may be from the head
# 30 and 31 December 2026, 18 files: of the turns up to one height above or beside a head with no foot around, 50 to 56 of
# 100 came after a long ball, as many as of the headers counted before (53); of those at somebody's feet only 22.
JUMP = 1.           # the same for one who jumps or stretches, when no foot is near
BELOW = .35         # further below the head it is no header
CLEAR = .8          # how far every foot has to be then
FAST = 3.               # player heights per second, before and after
SLOW,RISE = 1.5,1.      # afterwards less will do when it goes up; from the chest it falls to his feet
# Those that go on slowly but not down (53 to 57 of 100), and those whose ball was lost for a moment (61), are headers as well.
SOFT,DROPS = .6,.6  # heights per second afterwards, and downwards, with no foot near
LOST,MEET = .8,.6   # seconds between two sightings on one path, and how close both paths come to each other then
# On video a ball that turned 43 degrees had met nobody's head; of the turns from 40 to 50 close to a head only 29 of 100
# came after a long ball, from 75 on 56.
TURN = 50.              # degrees


class HeaderTracker:
    def __init__(self):
        self.done = []      # time, team 0 or 1, or None for a duel
        self.clear()

    def clear(self):
        self.offset = 0.,0.
        self.balls = deque(maxlen=4)    # time, x, y without camera movement
        self.frames = deque()           # time, camera offset, players

    def observe(self,now,point,shift,players,stop=False):
        """players: team, middle x, middle y, height. Returns a new header or None.

        A header is known only after the ball was seen twice on its new path.
        The result is time, team, start and end of that path, and the player.
        """
        if stop or shift is None or self.frames and now-self.frames[-1][0]>.55:
            self.clear()
            if stop or shift is None:
                return None
        else:
            self.offset = self.offset[0]+shift[0],self.offset[1]+shift[1]
        self.frames.append((now,self.offset,players))
        while now-self.frames[0][0]>2:
            self.frames.popleft()
        if point is None:
            return None
        self.balls.append((now,point[0]-self.offset[0],point[1]-self.offset[1]))
        found = self.turn() if len(self.balls)==4 else None
        if not found or self.done and found[0]-self.done[-1][0]<1:
            return None
        self.done.append(found[:2])
        return found

    def turn(self):
        a0,a,b,b1 = self.balls
        gone = max(a[0]-a0[0],b1[0]-b[0])>.45
        if max(a[0]-a0[0],b1[0]-b[0])>LOST or b[0]-a[0]>.75:
            return None
        before = [(a[k]-a0[k])/(a[0]-a0[0]) for k in (1,2)]
        after = [(b1[k]-b[k])/(b1[0]-b[0]) for k in (1,2)]
        angle = abs((degrees(atan2(after[1],after[0])-atan2(before[1],before[0]))+180)%360-180)
        if angle<TURN:
            return None
        # Where the old path and the new path come closest to each other.
        best = None
        for step in range(11):
            t = a[0]+(b[0]-a[0])*step/10
            p = [a[k+1]+before[k]*(t-a[0]) for k in (0,1)]
            q = [b[k+1]-after[k]*(b[0]-t) for k in (0,1)]
            gap = hypot(p[0]-q[0],p[1]-q[1])
            if best is None or gap<best[0]:
                best = gap,t,(p[0]+q[0])/2,(p[1]+q[1])/2
        gap,t,x,y = best
        frames = [f for f in self.frames if a[0]<=f[0]<=b[0] and f[2]]
        if not frames:
            return None
        _,offset,players = min(frames,key=lambda f:abs(f[0]-t))
        x,y = x+offset[0],y+offset[1]
        heads = sorted((hypot(x-px,y-py+HEAD*h)/h,team,px,py,h) for team,px,py,h in players if h)
        if not heads or heads[0][0]>JUMP:
            return None
        clear = not any(hypot(x-u,y-v-FOOT*k)<CLEAR*k for _,u,v,k in players if k)
        if heads[0][0]>REACH and not (clear and (y-heads[0][3])/heads[0][4]+HEAD<=BELOW):
            return None
        distance,team,px,py,h = heads[0]
        enough = SLOW if after[1]<-RISE*h else FAST
        if clear and not gone and distance<=REACH and after[1]<DROPS*h:
            enough = SOFT
        if (gap>(MEET if gone else 1.2)*h or hypot(*before)<FAST*h or hypot(*after)<enough*h
                or any(hypot(x-u,y-v-FOOT*k)<.5*k for _,u,v,k in players if k)):
            return None
        # Seen at a foot of the same player just before or after: a pass at first touch, not a header.
        for when,bx,by in (a,b):
            _,away,crowd = min(self.frames,key=lambda f:abs(f[0]-when))
            if any(who==team and hypot(bx+away[0]-u,by+away[1]-v-FOOT*k)<.5*k
                   and hypot(u-away[0]-px+offset[0],v-away[1]-py+offset[1])<.8*k for who,u,v,k in crowd if k):
                return None
        rival = next((r[0] for r in heads if r[1]!=team),9.)
        path = [(p[0],p[1]+self.offset[0],p[2]+self.offset[1]) for p in (b,b1)]
        return t,team if rival-distance>=.25 else None,path,(px-offset[0]+self.offset[0],
                                                           py+FOOT*h-offset[1]+self.offset[1])

    def stats(self,end):
        result = {}
        for name,seconds in (("30s",30),("60s",60),("laga",None)):
            recent = [team for t,team in self.done if t<=end and (seconds is None or t>end-seconds)]
            for key,team in (("a",0),("b",1),("duel",None)):
                result[f"sundulan_{key}_{name}"] = sum(k==team for k in recent)
        return result


def at_goal(ground,path,feet):
    """Side and distance when the header flies at a goal, or None.

    The player's feet give the true place. The ball itself is in the air and
    projects too far away, but its movement is still about right.
    """
    place,first,last = ground(*feet),ground(*path[0][1:]),ground(*path[1][1:])
    if not place or not first or not last:
        return None
    side = 1 if place[0]>52.5 else -1
    depth = 105-place[0] if side==1 else place[0]
    dt,gain = path[1][0]-path[0][0],side*(last[0]-first[0])
    if depth>18 or gain<=0 or not 7<=hypot(last[0]-first[0],last[1]-first[1])/dt<=45:
        return None
    aim = place[1]+(last[1]-first[1])*depth/gain
    if not 34-10<=aim<=34+7:
        return None
    return side,hypot(depth,place[1]-34)
