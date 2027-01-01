"""Shots seen on the video: a fast ball towards the goal, or a ball in the goal.

The ball is often lost the moment it is kicked. Then a shot is inferred: an
attacker had the ball in front of goal, and next it is back near the goal line
or the broadcast cuts away. Shots nobody could see still make the numbers a
lower bound.
"""
from collections import deque
from math import hypot


GOAL = 34.          # middle of the goal, in metres from the far touchline
CLOSE = 16.5
FASTEST = 45.
FRONT = 18.         # an attacker on the ball this close, not out wide, is danger
WIDE = 15.
LATEST = 3.5        # seconds from the last touch to the sign that he shot
CLOSEST = 8.        # from here a dribble may go on out of sight for a second more
DUEL = 12.          # metres between the touches of two players fighting for the ball
HELD = .5           # seconds on the ball that settle who had it
CROSS = 5.          # seconds from a cross in front of goal to the replay of the attempt
LAID = .6           # seconds a ball lies still before a free kick
CORNER = 27.        # metres beside the goal; from further out it is a corner or a cross
MOUTH = 5.          # half the goal, and room for a ball that is not quite placed right
APART = 4.          # metres between a highlight and the ball that is seen meanwhile
STILL = .6          # metres; a highlight seen twice this close together is no flying ball
DART = 6.           # metres; from closer a ball that jumps to the line may be a loose one
BACKPASS = 2.5      # seconds a long ball back to the keeper takes
FAR = 20.           # metres from the goal line where such a ball comes from
DIVE = 3.           # seconds from the ball in front of goal to the keeper on the ground
MELEE = 11.         # metres to the goal line and to the middle of the goal
REPLAY = 12.        # after a cut, the same goal this soon is the same shot again


class ShotTracker:
    def __init__(self):
        self.done = []       # time, team, distance
        self.waiting = []    # time, side, distance, team or None, until the direction is known
        self.owners = {}     # time and side of a waiting shot: the team that had the ball
        self.inferred = []   # time, team; those of done that were not seen flying
        self.dangers = []    # time, team, distance; an attacker on the ball in front of goal
        self.told = None     # when the last shot was noticed, team, distance
        self.shown = {1:float("-inf"),-1:float("-inf")}   # last shot at each goal, kept across cuts
        self.broke = float("-inf")                        # last moment of a close-up or replay
        self.clear()

    def clear(self):
        """Never join the ball's path across a camera break."""
        self.path = deque()
        self.joined = float("-inf")
        self.touches = deque()
        self.kept = None     # last touch: time, team, how many in a row, ball
        self.air = deque(maxlen=5)   # time, isolated highlights in metres
        self.threat = None   # last touch in front of a goal: time, team, side, distance, depth, y
        self.before = None   # the attacker's touch just before a defender lunged at the ball
        self.origin = None   # last touch within shooting range: time, team, side, distance, depth, y
        self.laid = None     # a ball lying still: first and last time, x, y
        self.kicked = float("-inf")   # when that ball was seen flying at the goal, not yet sure
        self.sweep = None    # a cross that was only seen on both wings, like cross
        self.cross = None    # a cross in the goal mouth or a miss, until a replay: time, side, distance
        self.melee = None    # the ball last seen close in front of goal: time, side, distance
        self.astray = 0      # sightings elsewhere since then
        self.seen = float("-inf")
        self.cut = None
        self.goal = {1:[],-1:[]}
        self.dives = deque()  # time and side: the keeper lies on the ground
        self.last = {1:float("-inf"),-1:float("-inf")}

    def observe(self,now,point,touch,direction,stop=False,broken=False,cut=False):
        """point is the measured ball in metres; direction is None if unsure.

        broken: the ball was found again elsewhere, so its speed is unknown.
        cut: the stop is a close-up or replay, not a frozen or hidden video.
        """
        if direction:
            for t,side,distance,team in self.waiting:
                attacker = 0 if side==direction else 1
                if now-t<=300 and team in (None,attacker) and self.owners.get((t,side),attacker)==attacker:
                    key = "a" if side==direction else "b"
                    self.done.append((t,key,distance))
                    if team is not None:
                        self.inferred.append((t,key))
                    if now-t<=6:
                        self.told = now,key,distance
            self.waiting.clear()
            self.owners.clear()
        before = self.broke
        if stop and cut:
            self.broke = now
        if stop:
            melee,since = self.melee,self.cut
            if melee and melee[0]<before<now-.6:
                melee = None        # play went on in between
            self.stopped(now,direction,cut)
            if cut and melee:
                self.after_melee(now,direction,melee,now if since is None else since)
            return
        if self.cut is not None:
            self.cut = self.threat = None
        while self.path and now-self.path[0][0]>4:
            self.path.popleft()
        while self.touches and now-self.touches[0][0]>3:
            self.touches.popleft()
        if touch is not None:
            self.touches.append((now,touch))
            again = self.kept and self.kept[1]==touch and now-self.kept[0]<=1
            self.kept = now,touch,self.kept[2]+1 if again else 1,point
        if point is None:
            return
        if broken:
            self.joined = now
        self.path.append((now,*point))
        side = 1 if point[0]>52.5 else -1
        self.follow_melee(now,point,side)
        self.cross = (self.crossed(side) or self.swept(touch,side) or self.missed(touch,side,direction)
                      or self.over(touch,side,direction) or self.darted(touch,side)
                      or self.parried(touch,side))
        self.watch(now,point,touch,side,direction)
        found = (self.placed(now,point,side) or self.fast(side) or self.redirected(side,direction)
                 or self.angled(side) or self.in_goal(side,now))
        if not found or self.repeated(side,now):
            return
        # A defender playing the ball back to his keeper is not a shot.
        owner = self.played(now)
        if direction and owner not in (None,0 if side==direction else 1):
            return
        self.last[side] = self.shown[side] = now
        self.threat = self.origin = self.laid = None
        self.waiting.append((found[0],side,found[1],None))
        if owner is not None:
            self.owners[found[0],side] = owner
        if direction:
            self.observe(now,None,None,direction)

    def stopped(self,now,direction,cut):
        """A break in play; a replay right after an attempt confirms it."""
        last,threat,since,cross = self.last,self.threat,self.cut,self.cross
        self.clear()
        self.last = last
        start = now if since is None else since
        if cut and cross and not (threat and start-threat[0]<=LATEST):
            self.cut = start
            if .5<=self.cut-cross[0]<=CROSS:
                self.cross = cross
                if now-self.cut>=1:
                    self.finished(now,direction)
            return
        if cut and threat:
            self.cut = start
            if self.cut-threat[0]>LATEST:
                return
            self.threat = threat
            # A flicker is no cut.
            if now-self.cut>=1:
                self.infer(now,direction)

    def follow_melee(self,now,point,side):
        """Remember the ball close in front of goal, whoever seems to have it.

        Away from the goal line it must have moved: before a goal kick it lies
        there as well, and the broadcast shows the keeper. A single find with no
        ball for seconds before it is a spot: NED - MEX, 64:49, next to the keeper
        while the ball was out on the far side and a substitution followed.
        """
        depth,across = self.depth(point[0],side),abs(point[1]-GOAL)
        if max(depth,across)<=MELEE:
            moved = any(now-t<=2.5 and hypot(x-point[0],y-point[1])>=2 for t,x,y in self.path)
            self.melee = (now,side,hypot(depth,across)) if moved or depth<=2.5 and len(self.path)>1 else None
            self.astray = 0
        elif self.melee:
            # A spot elsewhere much later may be a boot. The ball itself is seen
            # leaving at once, or seen again.
            t,x,y = self.path[-2] if len(self.path)>1 else (now,*point)
            left = 0<now-t<=1 and t==self.melee[0] and hypot(point[0]-x,point[1]-y)<=FASTEST*(now-t)
            self.astray += 1
            if left or self.astray>=2:
                self.melee = None

    def after_melee(self,now,direction,melee,start):
        """Close in front of goal, out of sight, and the broadcast cuts away.

        In a crowd nobody can tell who had the ball, but the camera only leaves
        a ball there after an attempt.
        """
        t,side,distance = melee
        if start-t>LATEST:
            return
        self.cut = start
        if now-start<1:
            self.melee = melee
        elif self.shown[side]<t-5:
            self.add(t,side,distance,direction)

    def played(self,now):
        """The team that clearly had the ball before it flew off, or None."""
        teams = [team for _,team in self.touches]
        if len(teams)<2:
            return None
        if len(set(teams))==1:
            return teams[0]
        # The opponent lost it to a player who then kept it for a moment.
        run = []
        for t,team in reversed(self.touches):
            if team!=teams[-1]:
                break
            run.append(t)
        return teams[-1] if len(run)>=3 and run[0]-run[-1]>=HELD and now-run[0]<=1.5 else None

    def watch(self,now,point,touch,side,direction):
        """Remember who had the ball in front of goal, and notice where it went."""
        depth,across = self.depth(point[0],side),abs(point[1]-GOAL)
        hidden,self.seen = now-self.seen,now
        threat = self.threat
        if threat and (side!=threat[2] or depth>24
                       or now-threat[0]>LATEST+(threat[4]<=CLOSEST)):
            threat = self.threat = None
        if touch is not None and direction and self.passing(touch,side,direction):
            touch = None
        if threat and touch is None:
            gain,moved = threat[4]-depth,hypot(threat[4]-depth,point[1]-threat[5])
            if moved>=10 and gain<.25*moved:
                # Seen travelling sideways: a pass or a cross, not his shot.
                threat = self.threat = None
        if touch is None and self.before and direction and self.lunged(now,point,depth):
            self.infer(now,direction,self.before)
            return
        if touch is None and self.struck(now,point,depth):
            self.infer(now,direction)
            return
        lost = threat and sum(t>threat[0] for t,_,_ in self.path)<=3
        if (lost and touch is None and hidden>=.45 and depth<=4.5 and threat[4]-depth>=3
                and GOAL-24<=point[1]<=GOAL+9):
            # Later than this the defender may have passed it back himself.
            self.infer(now,direction,duel=now-threat[0]<=1 and GOAL-8<=point[1]<=GOAL+5)
            return
        distance = hypot(depth,across)
        if self.long(now,point,touch,side,depth):
            self.infer(now,direction,self.origin)
            return
        if touch is None:
            return
        old,self.before = self.threat,None
        if (old and direction and now-old[0]<=.6 and old[1]==(0 if side==direction else 1)!=touch
                and hypot(old[4]-depth,old[5]-point[1])<=4.5):
            self.before = old
        self.origin = (now,touch,side,distance,depth,point[1]) if 14<=depth<=36 and across<=20 else None
        if depth>FRONT or across>WIDE:
            self.threat = None
            return
        self.threat = now,touch,side,distance,depth,point[1]
        if direction and touch==(0 if side==direction else 1):
            key = "ab"[touch]
            if not any(k==key and now-t<=3 for t,k,_ in self.dangers[-2:]):
                self.dangers.append((now,key,distance))

    def passing(self,touch,side,direction):
        """A ball that flies past a defender towards his goal is not his."""
        if not self.threat or touch==(0 if side==direction else 1) or len(self.path)<2:
            return False
        (t,x,y),(now,u,v) = self.path[-2],self.path[-1]
        return (t>=self.joined and 0<now-t<=.45 and self.depth(u,side)<self.depth(x,side)
                and 16<=hypot(u-x,v-y)/(now-t)<=FASTEST)

    def lunged(self,now,point,depth):
        """A defender slid in as the attacker shot, and seemed to have the ball."""
        t,_,_,_,far,y = self.threat or self.before
        dt = now-t
        return (0<dt<=.45 and far-depth>=2 and 16<=hypot(far-depth,point[1]-y)/dt<=FASTEST
                and self.struck(now,point,depth,self.before))

    def struck(self,now,point,depth,source=None):
        """From the last touch in front of goal to the goal line, faster than anyone runs."""
        source = source or self.threat
        if not source or depth>4.5:
            return False
        t,_,_,_,far,y = source
        gain,dt = far-depth,now-t
        if gain<5 or not 0<dt<=1 or not 16<=hypot(gain,point[1]-y)/dt<=FASTEST:
            return False
        return GOAL-16<=y+(point[1]-y)*far/gain<=GOAL+9

    def long(self,now,point,touch,side,depth):
        """Kicked from range and next seen close to the goal, too fast for a pass."""
        if not self.origin or touch is not None or depth>9:
            return False
        t,_,start,_,far,y = self.origin
        gain,dt = far-depth,now-t
        if start!=side or not 0<dt<=2.2 or gain<10 or not 14<=hypot(gain,point[1]-y)/dt<=FASTEST:
            return False
        # Straight on to the goal line, with more room at the far side as in fast().
        return GOAL-16<=y+(point[1]-y)*far/gain<=GOAL+9

    def crossed(self,side):
        """The ball flew from the wing into the goal mouth, or None.

        Headers and volleys are too quick to see: the ball vanishes among the
        players. Only a replay right after it tells an attempt from a clearance.
        """
        now,x,y = self.path[-1]
        if self.depth(x,side)>9 or abs(y-GOAL)>7:
            return None
        for t,u,v in reversed(self.path):
            if t<self.joined or now-t>1.6:
                return None
            if self.depth(u,side)>25:
                return None
            if abs(v-GOAL)>=11:
                fast = 14<=hypot(x-u,y-v)/(now-t)<=FASTEST
                return (now,side,self.distance((now,x,y),side)) if fast and abs(y-v)>=10 else None
        return None

    def swept(self,touch,side):
        """Lost on one wing and back on the other, close to the goal line, or None.

        In between it flew through the goal mouth where it could not be seen.
        It still counts while the ball rolls on with nobody on it.
        """
        if touch is not None or len(self.path)<2:
            self.sweep = None
            return None
        (t,u,v),(now,x,y) = self.path[-2],self.path[-1]
        if self.sweep and self.sweep[1]==side and now-self.sweep[0]<=2.5:
            return self.sweep
        self.sweep = None
        wide,near = v-GOAL,y-GOAL
        if (not .5<now-t<=2 or self.depth(u,side)>18 or self.depth(x,side)>6
                or wide*near>=0 or abs(wide)<11 or abs(near)<7
                or not 12<=hypot(x-u,y-v)/(now-t)<=FASTEST):
            return None
        # The attempt came while the ball was out of sight.
        self.sweep = (t+now)/2,side,self.distance((now,x,y),side)
        return self.sweep

    def missed(self,touch,side,direction):
        """Kicked from in front of goal and over the line beside it, or None.

        A pass too long ends there as well; again the replay tells.
        """
        now,x,y = self.path[-1]
        if not self.origin or touch is not None or self.depth(x,side)>2.5 or abs(y-GOAL)>20:
            return None
        t,team,start,distance,far,v = self.origin
        if start!=side or not 0<now-t<=3.2 or direction and team!=(0 if side==direction else 1):
            return None
        speed = hypot(far-self.depth(x,side),y-v)/(now-t)
        return (now,side,distance) if 10<=speed<=FASTEST else None

    def darted(self,touch,side):
        """From in front of goal to the goal line at once, nobody seen on it, or None.

        The kicker often cannot be told in a crowd. The replay tells an attempt
        from a clearance.
        """
        if touch is not None or len(self.path)<2:
            return None
        (t,u,v),(now,x,y) = self.path[-2],self.path[-1]
        far,depth = self.depth(u,side),self.depth(x,side)
        length = hypot(x-u,y-v)
        if (t<self.joined or not 0<now-t<=.7 or not DART<=far<=25 or abs(v-GOAL)>WIDE
                or depth>3 or abs(y-GOAL)>20 or far-depth<.55*length
                or not 20<=length/(now-t)<=FASTEST):
            return None
        return now,side,self.distance((t,u,v),side)

    def parried(self,touch,side):
        """From in front of goal through its mouth and out over the line beside it, or None.

        The keeper pushed it round the post: too slow for a shot by then. A
        cross from the wing that everybody missed goes the same way, so the
        ball may not have come from there. The replay tells the rest.
        """
        now,x,y = self.path[-1]
        if touch is not None or self.depth(x,side)>1 or not 5<=abs(y-GOAL)<=20:
            return None
        mouth = False
        for t,u,v in reversed(self.path):
            if t<self.joined or now-t>2.8 or any(at>=t for at,_ in self.touches):
                return None
            far = self.depth(u,side)
            if far<=5.5 and abs(v-GOAL)<=4:
                mouth = True
            elif mouth and DART<=far<=20:
                # Crossing the goal, from the other half of its front.
                if abs(v-GOAL)>WIDE or (v-GOAL)*(y-GOAL)>=0 or any(
                        t-1.5<=at<t and abs(b-GOAL)>=20 for at,_,b in self.path):
                    return None
                return now,side,self.distance((t,u,v),side)
        return None

    def over(self,touch,side,direction):
        """Kicked hard at the goal from in front of it and still in the air, or None.

        Over the bar the ball never comes down where it can be placed on the
        pitch. A pass to a team-mate starts the same; the replay tells.
        """
        now,x,y = self.path[-1]
        if not self.threat or touch is not None or self.depth(x,side)>9:
            return None
        t,team,start,distance,far,v = self.threat
        gain = far-self.depth(x,side)
        length = hypot(gain,y-v)
        if (start!=side or direction and team!=(0 if side==direction else 1) or not 0<now-t<=1.2
                or gain<5 or gain<.45*length or not 14<=length/(now-t)<=FASTEST):
            return None
        return (now,side,distance) if GOAL-16<=v+(y-v)*far/gain<=GOAL+9 else None

    def finished(self,now,direction):
        """Count the attempt that a replay confirmed, for the attacking team."""
        t,side,distance = self.cross
        self.cross = None
        if self.repeated(side,t):
            return
        self.last[side] = self.shown[side] = t
        self.waiting.append((t,side,distance,None if not direction else 0 if side==direction else 1))
        if direction:
            self.observe(now,None,None,direction)

    def dived(self,now,side,direction):
        """The keeper went to ground right after the ball was in front of his goal.

        A shot he holds or turns away is often never seen flying. Seen twice,
        because one picture can show him bending down. A ball last seen on the
        wing was a cross he came for.
        """
        while self.dives and now-self.dives[0][0]>.8:
            self.dives.popleft()
        self.dives.append((now,side))
        times = [t for t,s in self.dives if s==side]
        if len(times)<2:
            return
        ball = [(t,x,y) for t,x,y in self.path if 0<=times[0]-t<=DIVE and (x>52.5)==(side==1)]
        # What he turned away may be on the wing by now.
        mouth = [k for k,(_,x,y) in enumerate(ball) if max(self.depth(x,side),abs(y-GOAL))<=CLOSEST]
        if mouth:
            ball = ball[:mouth[-1]+1]
        front = [p for p in ball if CLOSEST<=self.depth(p[1],side)<=28 and abs(p[2]-GOAL)<=WIDE]
        if not front or abs(ball[-1][2]-GOAL)>12 or self.repeated(side,now):
            return
        attacker = 0 if side==direction else 1
        if direction and self.played(front[-1][0]) not in (None,attacker):
            return
        # TOR - RSO, 73:31: a long ball back to the keeper, who dived at the feet of the striker.
        if direction and self.kept and self.kept[1]!=attacker and self.kept[2]>=3 and 0<=front[-1][0]-self.kept[0]<=BACKPASS \
                and self.kept[3] and self.depth(self.kept[3][0],side)>=FAR:
            return
        t,x,y = front[-1]
        self.last[side] = self.shown[side] = now
        self.threat = self.origin = self.cross = None
        self.waiting.append((t,side,self.distance((t,x,y),side),attacker if direction else None))
        if direction:
            self.observe(now,None,None,direction)

    def scramble(self,team):
        """One touch by this team right after the other one had the ball.

        In a duel the nearest player is easily the wrong one. A defender who
        meets a cross from the wing is not in a duel with the crosser.
        """
        teams = [q for _,q in self.touches]
        if len(teams)<3 or teams[-1]!=team or teams.count(team)!=1:
            return False
        places = {t:(x,y) for t,x,y in self.path}
        here,there = (places.get(self.touches[k][0]) for k in (-1,-2))
        return not here or not there or hypot(here[0]-there[0],here[1]-there[1])<=DUEL

    def infer(self,now,direction,source=None,duel=False):
        t,team,side,distance = (source or self.threat)[:4]
        self.threat = self.origin = None
        attacker = 0 if side==direction else 1
        if duel and self.scramble(team):
            team = attacker if direction else None
        if self.repeated(side,now) or (direction and team!=attacker):
            return
        self.last[side] = self.shown[side] = now
        self.waiting.append((t,side,distance,team))
        if direction:
            self.observe(now,None,None,direction)

    def danger(self,now,direction):
        """Team and distance while an attacker has the ball in front of goal."""
        if not self.threat or not direction or not 0<=now-self.threat[0]<=2:
            return None
        team,side,distance = self.threat[1:4]
        return ("ab"[team],distance) if team==(0 if side==direction else 1) else None

    def scored(self,t,key):
        """A goal on the board proves a shot, even one that was never seen."""
        if not any(k==key and -15<=stamp-t<=5 for stamp,k,_ in self.done):
            self.done.append((t,key,float("inf")))
            self.inferred.append((t,key))

    def flying(self,now,spots,direction):
        """A shot in the air casts no shadow nearby, so the ball tracker drops it.

        Specks on the turf stay put. Only one highlight that moves evenly and
        fast at the goal in three pictures in a row is a shot.
        """
        if self.air and now-self.air[-1][0]>.35:
            self.air.clear()
        best = None
        still = [p for _,old in self.air for p in old]
        spots = [(x,y) for x,y in spots]
        moving = [p for p in spots if not any(hypot(p[0]-u,p[1]-v)<=STILL for u,v in still)]
        for x,y in moving:
            side = 1 if x>52.5 else -1
            if self.depth(x,side)<=14:
                path = self.flight([(now,x,y)],len(self.air)-1)
                if len(path)>=3 and self.on_target(path,side) and not self.elsewhere(path) and (best is None or len(path)>len(best[1])):
                    best = side,path
        self.air.append((now,tuple(spots)))
        if best:
            side,path = best
            self.add(path[-1][0],side,self.distance(path[-1],side),direction)

    def elsewhere(self,path):
        """The ball itself was seen moving somewhere else during that flight.

        Two specks of turf and a boot lined up like a shot while the ball was cleared:
        GER - MEX, 90:00. A boot taken for the ball stays put, so it proves nothing.
        """
        seen = []
        for t,x,y in self.path:
            if path[-1][0]<=t<=path[0][0]:
                _,u,v = min(path,key=lambda p:abs(p[0]-t))
                if hypot(x-u,y-v)>APART:
                    seen.append((x,y))
        return len(seen)>=2 and hypot(seen[-1][0]-seen[0][0],seen[-1][1]-seen[0][1])>=2

    def flight(self,path,k):
        """Extend a path backwards in time as long as its speed stays even."""
        if k<0:
            return path
        t,spots = self.air[k]
        end,best = path[-1],path
        others = [p for j,(_,old) in enumerate(self.air) if j!=k for p in old]
        for x,y in spots:
            if any(hypot(x-u,y-v)<=STILL for u,v in others):
                continue
            dt = end[0]-t
            v = (end[1]-x)/dt,(end[2]-y)/dt
            if not 14<=hypot(*v)<=50:
                continue
            if len(path)>1:
                after = path[-2]
                gap = after[0]-end[0]
                w = (after[1]-end[1])/gap,(after[2]-end[2])/gap
                if hypot(v[0]-w[0],v[1]-w[1])>.35*max(hypot(*v),hypot(*w)):
                    continue
            found = self.flight(path+[(t,x,y)],k-1)
            if len(found)>len(best):
                best = found
        return best

    def on_target(self,path,side):
        end,start = path[0],path[-1]
        far = self.depth(start[1],side)
        gain,length = far-self.depth(end[1],side),hypot(end[1]-start[1],end[2]-start[2])
        if (length<5 or length/(end[0]-start[0])<20 or gain<.55*length
                or far>35 or abs(start[2]-GOAL)>20):
            return False
        return GOAL-24<=start[2]+(end[2]-start[2])*far/gain<=GOAL+9

    def repeated(self,side,t):
        """The shot just counted, seen a bit longer or once more in a replay."""
        last = self.shown[side]
        return abs(t-self.last[side])<4 or (last<self.broke and t-last<REPLAY)

    def add(self,t,side,distance,direction):
        """A shot recognised elsewhere, such as a header at the goal."""
        # It proves an attack on that goal, whoever seemed to have the ball before.
        for i,(stamp,goal,far,_) in enumerate(self.waiting):
            if goal==side and abs(t-stamp)<4:
                self.waiting[i] = stamp,goal,far,None
                self.owners.pop((stamp,side),None)
        if self.repeated(side,t):
            return
        self.last[side] = self.shown[side] = t
        self.waiting.append((t,side,distance,None))
        if direction:
            self.observe(t,None,None,direction)

    def remember(self,t,key,distance):
        """A shot that only became clear long after it was made."""
        if all(k!=key or abs(t-stamp)>=4 for stamp,k,_ in self.done):
            self.done.append((t,key,distance))

    @staticmethod
    def depth(x,side):
        return 105-x if side==1 else x

    def redirected(self,side,direction):
        """A header or volley from close in: slower than a kick, straight at the goal.

        Only right after the attackers had the ball, and with nobody on it;
        defenders clear the ball the other way.
        """
        if not direction or not self.touches:
            return None
        last,team = self.touches[-1]
        if team!=(0 if side==direction else 1):
            return None
        path = list(self.path)
        end = start = path[-1]
        for p in reversed(path[:-1]):
            dt,gain = start[0]-p[0],self.depth(p[1],side)-self.depth(start[1],side)
            length = hypot(start[1]-p[1],start[2]-p[2])
            if (not 0<dt<=.3 or p[0]<self.joined or p[0]<=last
                    or not 14<=length/dt<=FASTEST or gain<.6*length):
                break
            start = p
            far,span = self.depth(start[1],side),end[0]-start[0]
            gain = far-self.depth(end[1],side)
            if far>14:
                return None
            # Slower than this it is a pass that a team-mate can still catch.
            if (span<.2 or gain<4 or hypot(gain,end[2]-start[2])/span<16
                    or start[0]-last>2.5 or abs(start[2]-GOAL)>14):
                continue
            if GOAL-9<=start[2]+(end[2]-start[2])*far/gain<=GOAL+6:
                return start[0],self.distance(start,side)
        return None

    def fast(self,side):
        """At least two steps in a row, quick and straight at the goal."""
        path = list(self.path)
        if self.depth(path[-1][1],side)>14:
            return None
        run = [path[-1]]
        for a,b in zip(reversed(path[:-1]),reversed(path[1:])):
            dt = b[0]-a[0]
            gain = self.depth(a[1],side)-self.depth(b[1],side)
            speed = hypot(b[1]-a[1],b[2]-a[2])/dt if dt>0 else 0
            if a[0]<self.joined or dt>.45 or not 16<=speed<=FASTEST or gain<.55*speed*dt:
                break
            run.append(a)
        if len(run)<3:
            return None
        end,start = run[0],run[-1]
        length = hypot(end[1]-start[1],end[2]-start[2])
        gain = self.depth(start[1],side)-self.depth(end[1],side)
        # A ball in the air appears further away, so the far side gets more room.
        aim = start[2]+(end[2]-start[2])*self.depth(start[1],side)/gain
        if (length/(end[0]-start[0])<20 or length<5 or self.depth(start[1],side)>35
                or abs(start[2]-GOAL)>20 or not GOAL-24<=aim<=GOAL+9):
            return None
        return start[0],self.distance(start,side)

    def placed(self,now,point,side):
        """A free kick: the ball lay still, and is soon at the goal.

        From close to the goal line a shot travels mostly sideways, as a cross
        does. The place it was kicked from is known well here, so the line from
        there tells them apart. The flight itself may be hidden.
        """
        x,y = point
        if self.laid is None or now-self.laid[1]>2.5:
            self.laid = now,now,x,y
            return None
        first,last,u,v = self.laid
        # The map drifts a little while the ball lies there.
        if hypot(x-u,y-v)<=(1.5 if last-first>=LAID else .8):
            self.laid = first,now,u,v
            return None
        far,depth = self.depth(u,side),self.depth(x,side)
        length,dt = hypot(x-u,y-v),now-last
        if last-first<LAID or length<4 and dt<=.5:
            # Rolled on, or only just kicked.
            if last-first<LAID:
                self.laid = now,now,x,y
            return None
        if (not 0<far<=36 or abs(v-GOAL)>CORNER or far<3 and abs(v-GOAL)>20
                or hypot(far-11,v-GOAL)<=1.2        # the white penalty spot itself
                or not 12<=length/dt<=FASTEST):
            return None
        near = depth<=3 and abs(y-GOAL)<=MOUTH
        gain = far-depth
        straight = depth<=9 and gain>=1 and abs(y-GOAL)<=WIDE and (
            GOAL-MOUTH-2<=v+(y-v)*far/gain<=GOAL+MOUTH)
        # From in front of goal nobody crosses this hard; in the air the ball
        # seems further away. Two sightings, as for a ball lost on its way.
        high = (far>=14 and abs(v-GOAL)<=WIDE and depth<=6 and length/dt>=20 and gain>=.55*length
                and GOAL-20<=v+(y-v)*far/gain<=GOAL+9)
        if not (near or straight or high):
            return None
        sure = self.joined<=last and (near or straight) or 0<now-self.kicked<=.45
        self.kicked = now
        return (last,hypot(far,v-GOAL)) if sure else None

    def angled(self,side):
        """Seen all the way from a narrow angle into the goal mouth."""
        path = list(self.path)
        t,x,y = path[-1]
        if self.depth(x,side)>2.5 or abs(y-GOAL)>MOUTH:
            return None
        run = [path[-1]]
        for a,b in zip(reversed(path[:-1]),reversed(path[1:])):
            dt = b[0]-a[0]
            speed = hypot(b[1]-a[1],b[2]-a[2])/dt if dt>0 else 0
            if (a[0]<self.joined or dt>.45 or not 16<=speed<=FASTEST
                    or self.depth(a[1],side)<=self.depth(b[1],side)):
                break
            run.append(a)
        start = run[-1]
        far,beside = self.depth(start[1],side),abs(start[2]-GOAL)
        length,gain = hypot(x-start[1],y-start[2]),far-self.depth(x,side)
        if (len(run)<4 or length<7 or length/(t-start[0])<20 or far>14 or beside>20 or gain<1.5
                or not GOAL-MOUTH<=start[2]+(y-start[2])*far/gain<=GOAL+MOUTH):
            return None
        return start[0],self.distance(start,side)

    def in_goal(self,side,now):
        """The ball lies on the goal line between the posts, soon after the box."""
        t,x,y = self.path[-1]
        hits = self.goal[side]
        if self.depth(x,side)>1.6 or not GOAL-8<=y<=GOAL+5:
            hits.clear()
            return None
        hits.append(now)
        if len(hits)<2 or hits[-1]-hits[0]<.15:
            return None
        for p in reversed(self.path):
            if p[0]<hits[0] and 6<=self.depth(p[1],side)<=30 and abs(p[2]-GOAL)<=20:
                # PSG - VAL, 91:46: a cross that went along the goal line from the far wing.
                wing = any(p[0]<t<hits[0] and abs(v-GOAL)>20 for t,_,v in self.path)
                return (p[0],self.distance(p,side)) if hits[0]-p[0]<=3 and not wing else None
        return None

    def distance(self,p,side):
        return hypot(self.depth(p[1],side),p[2]-GOAL)

    def stats(self,end):
        result = {}
        for name,seconds in (("30s",30),("60s",60),("laga",None)):
            for key in "ab":
                shots = [d for t,k,d in self.done if k==key and t<=end and (seconds is None or t>end-seconds)]
                result[f"tembakan_{key}_{name}"] = len(shots)
                result[f"tembakan_dekat_{key}_{name}"] = sum(d<=CLOSE for d in shots)
                for field,rows in (("tembakan_dugaan",self.inferred),("bahaya",self.dangers)):
                    result[f"{field}_{key}_{name}"] = sum(
                        row[1]==key and row[0]<=end and (seconds is None or row[0]>end-seconds) for row in rows)
        return result

    def during(self,start,end):
        return {key:sum(k==key and start<t<=end for t,k,_ in self.done) for key in "ab"}
