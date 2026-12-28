"""Estimate defenders beaten and how easily each attack reaches the box."""
from collections import deque
from statistics import median
from math import hypot


class DefenseTracker:
    def __init__(self):
        self.possible = deque()
        self.crossings = deque()
        self.cross_seen = [None,None]
        self.events = deque()
        self.passes = deque()
        self.shots = deque()
        self.shot_seen = [None,None]
        self.seen = [None,None]
        self.source = None
        self.clear_tracks()

    def clear_tracks(self):
        self.lines = []
        self.line_cache = {}
        self.estimated = set()
        self.approach = {}
        self.crossed = {}
        self.marks = []
        self.before = {}
        self.release = {}
        self.path = [deque(),deque()]
        self.last_ball = None
        self.recent = {}
        self.last = None

    def counts(self,now,team,kind="dribble"):
        events = {"ball":self.crossings,"dribble":self.events,"pass":self.passes,"shot":self.shots}[kind]
        seen = (self.shot_seen if kind=="shot" else self.seen)[team]
        if kind=="ball":
            seen = self.cross_seen[team]
        return tuple(sum(now-span<t<=now and i==team for t,i,*_ in events)
                     if seen is not None and 0<=now-seen<span else None
                     for span in (30,60))

    def indications(self,now,team,kind):
        return tuple(sum(now-span<t<=now and i==team and k==kind
                         for t,i,k in self.possible) for span in (30,60))

    def suggest(self,now,i,kind):
        if not any(team==i and k==kind and now-t<1.6 for t,team,k in self.possible):
            self.possible.append((now,i,kind))

    def resolve(self,i,kind,start):
        self.possible = deque((t,team,k) for t,team,k in self.possible
                              if team!=i or k!=kind or t<start)

    def crossing(self,i,sign,u,sample,now,estimated):
        """One goalward crossing per approach, independent of possession."""
        if not sample.seen or sample.absolute is None:
            return
        x = sample.absolute
        gap = sign*(u-x)
        if not estimated:
            self.cross_seen[i] = now
        if gap<=-.65:
            # Rearm only after the ball itself retreats, not a moving line.
            if i in self.crossed:
                stamp,old_x = self.crossed[i]
                if now-stamp<.5 or gap>-1.25 or sign*(x-old_x)<1.25:
                    return
                del self.crossed[i]
            self.approach[i] = now,x,u,estimated
            return
        if estimated and i in self.approach:
            self.approach[i] = (*self.approach[i][:3],True)
        if gap<.65 or i not in self.approach:
            return
        stamp,start,front,held = self.approach.pop(i)
        dt = now-stamp
        gain = sign*(start-x)
        if not (0<dt<=.65 and 1<=gain<=2+45*dt and abs(u-front)<=2+11*dt):
            return
        self.cross_seen[i] = now
        self.crossed[i] = now,x
        if held or estimated:
            self.suggest(now,i,"ball")
        else:
            self.crossings.append((now,i))

    def track_flight(self,i,sign,u,sample,now,held=False):
        if not sample.seen or sample.absolute is None:
            return
        path = self.path[i]
        x,y = sample.absolute,getattr(sample,"lateral",None)
        gap = sign*(u-x)
        depth = x if sign==1 else 105-x
        if not held:
            self.shot_seen[i] = now
        # A sample on the stripe must not erase the approach to it.
        if (gap>.65 and y is not None and 0<=depth<=14 and sample.owner<0
                and getattr(sample,"pending_team",-1)<0
                and not any(team==i and now-t<1.6 for t,team,_ in self.shots)):
            for t,a,old_gap,b,_ in reversed(path):
                dt = now-t
                if not 0<dt<=.6 or b is None:
                    break
                gain = sign*(a-x)
                if gain<-.6:
                    break
                if old_gap>=-.65:
                    continue
                if (gain>=max(5,20*dt) and hypot(gain,y-b)<=45*dt
                        and abs(y+(y-b)*depth/gain-34)<=6):
                    self.suggest(now,i,"shot")
                    self.shot_seen[i] = now
                break
        path.append((now,x,gap,y,held))
        while now-path[0][0]>4:
            path.popleft()

    def pending_control(self,i,sign,u,players,line,sample,now):
        """A likely first touch is evidence only, never confirmed possession."""
        if (not sample.seen or sample.absolute is None or sample.owner>=0
                or getattr(sample,"pending_team",-1)!=1-i or sample.lateral is None):
            return
        x,y = sample.absolute,sample.lateral
        near = [(k,p) for k,p in players[1-i].items() if hypot(p[0]-x,p[1]-y)<=2.2]
        if len(near)!=1:
            return
        identity,foot = near[0]
        prev = self.release.get(i)
        if not prev or prev[2] is None or not 0<now-prev[0]<=1.6:
            return
        dt = now-prev[0]
        gain = sign*(prev[1]-x)
        if prev[2]!=identity:
            if (prev[3]<-.65 and sign*(u-x)>.65 and sign*(u-foot[0])>.35
                    and 3<=gain<=2+32*dt):
                self.suggest(now,i,"pass")
            return
        for k in line:
            old = self.before.get((i,k))
            a,b = players[i][k]
            if (old and old[2]==identity and 0<now-old[0]<=1.2
                    and (i,k) not in self.recent and abs(b-foot[1])<=8
                    and sign*(a-x)>.65 and sign*(a-foot[0])>.35
                    and 1<=sign*(old[1]-x)<=2+14*(now-old[0])
                    and sign*(old[3][0]-foot[0])>.65):
                self.suggest(now,i,"dribble")
                break

    def hold_line(self,i,sign,view,shift,sample,now):
        if i not in self.line_cache:
            return
        stamp,u,top,bottom = self.line_cache[i]
        if now-stamp>.8 or shift is None:
            del self.line_cache[i]
            self.approach.pop(i,None)
            return
        if view is not None:
            top,bottom = view.column(u,35),view.column(u,335)
            self.crossing(i,sign,u,sample,now,True)
            self.track_flight(i,sign,u,sample,now,True)
        else:
            if i in self.approach:
                self.approach[i] = (*self.approach[i][:3],True)
            # Translate the sloping screen line without inventing field positions.
            dx,dy = shift
            delta = dx-dy*(bottom-top)/300
            top,bottom = top+delta,bottom+delta
        self.line_cache[i] = stamp,u,top,bottom
        self.estimated.add(i)
        self.lines.append((i,top,bottom))

    def observe(self,tracker,sample,now,stop=False):
        for events in (self.events,self.passes,self.shots,self.possible,self.crossings):
            while events and now-events[0][0]>=60:
                events.popleft()
        body = tracker.body
        mode = tracker.orientation
        view = getattr(getattr(body,"pitch",None),"view",None)
        if (stop or not body or not tracker.teams
                or not (mode.manual or (mode.confirmed and not mode.conflict))):
            self.clear_tracks()
            return
        source = (tuple(tracker.teams),tracker.direction,body.generation)
        if self.source and source[0]!=self.source[0]:
            self.crossings.clear()
            self.cross_seen = [None,None]
            self.possible.clear()
            self.events.clear()
            self.passes.clear()
            self.shots.clear()
            self.shot_seen = [None,None]
            self.seen = [None,None]
        if (source!=self.source or self.last is None or now-self.last>.65
                or body.shift is None):
            self.clear_tracks()
        elif body.ball.discontinuity:
            self.approach.clear()
            self.before.clear()
            self.release.clear()
            self.path = [deque(),deque()]
        # Bridge brief occlusion using measured endpoints only. A longer
        # absence invalidates the previous carrier and the shot trajectory.
        if self.last_ball is not None and now-self.last_ball>.65:
            self.path = [deque(),deque()]
            self.release.clear()
            self.before.clear()
        if sample.seen and sample.absolute is not None:
            self.last_ball = now
        self.source,self.last = source,now
        self.lines,self.marks = [],[]
        self.estimated.clear()
        if not view or not tracker.visible:
            for i,sign in enumerate((tracker.direction,-tracker.direction)):
                self.hold_line(i,sign,view,body.shift,sample,now)
            # Retain measured touches through short occlusions; the gap,
            # camera and identity checks above still end discontinuous play.
            return
        self.before = {k:v for k,v in self.before.items() if now-v[0]<=1.2}
        self.recent = {k:t for k,t in self.recent.items() if now-t<3}
        feet = {}
        players = [{},{}]
        for i,group in enumerate(tracker.visible):
            for xy in group:
                identity = body.ids.get(xy)
                size = body.sizes.get(xy)
                if identity is None or not size:
                    continue
                x,y = xy
                foot = y+.46*size[1]
                point = view.ground(x,foot)
                if point is None:
                    continue
                players[i][identity] = point
                feet[i,identity] = (x,foot)
                if now-self.recent.get((i,identity),-100)<1.8:
                    self.marks.append((x,foot))
        if sample.seen and sample.owner in (0,1):
            self.before = {k:v for k,v in self.before.items() if k[0]!=sample.owner}
            self.release.pop(sample.owner,None)
        for i,sign in enumerate((tracker.direction,-tracker.direction)):
            # Use the deepest visible outfield group in its own half.
            backs = sorted((sign*(x-52.5),k) for k,(x,y) in players[i].items()
                           if sign*(x-52.5)<=0)
            if len(backs)<2:
                self.hold_line(i,sign,view,body.shift,sample,now)
                continue
            # Keep a covering defender even when the rest of the line steps up.
            # Exclude an isolated central keeper only near the goal mouth.
            x0,y0 = players[i][backs[0][1]]
            if (backs[1][0]-backs[0][0]>10 and min(x0,105-x0)<7 and abs(y0-34)<10):
                backs = backs[1:]
            if len(backs)<2:
                self.hold_line(i,sign,view,body.shift,sample,now)
                continue
            line = [k for depth,k in backs[:5] if depth-backs[1][0]<=10]
            u = players[i][line[0]][0]
            top,bottom = view.column(u,35),view.column(u,335)
            self.lines.append((i,top,bottom))
            self.line_cache[i] = now,u,top,bottom
            self.crossing(i,sign,u,sample,now,False)
            self.track_flight(i,sign,u,sample,now)
            self.pending_control(i,sign,u,players,line,sample,now)
            if not sample.seen or sample.owner!=1-i or sample.absolute is None:
                continue
            carrier = players[1-i].get(sample.identity)
            if carrier is None:
                # PossessionTracker stores the measured offset even if the
                # carrier lacks a ByteTrack ID. Defenders still require IDs.
                offset = getattr(sample,"foot_offset",None)
                if (sample.identity is not None or not offset or sample.lateral is None
                        or offset[0]**2+offset[1]**2>2.2**2):
                    continue
                carrier = sample.absolute-offset[0],sample.lateral-offset[1]
            self.seen[i] = now
            # A completed pass must cross the deepest visible defender,
            # with a different teammate controlling it beyond the line.
            prev = self.release.get(i)
            self.release[i] = now,sample.absolute,sample.identity,sign*(u-sample.absolute)
            switched = (prev and prev[2] is not None and sample.identity is not None
                        and prev[2]!=sample.identity)
            # Two controlled endpoints can indicate a pass even if a tracking
            # ID dropped, but only when a single runner could not cover the gap.
            if (prev and (prev[2] is None or sample.identity is None)
                    and 0<now-prev[0]<=1.2 and prev[3]<-.65
                    and sign*(u-sample.absolute)>.65 and sign*(u-carrier[0])>.35
                    and max(5,2+12*(now-prev[0]))<sign*(prev[1]-sample.absolute)<=2+32*(now-prev[0])):
                self.suggest(now,i,"pass")
            if switched or getattr(sample,"passed",False):
                if (switched and 0<now-prev[0]<=1.6 and prev[3]<-.65
                        and sign*(u-sample.absolute)>.65 and sign*(u-carrier[0])>.35
                        and 1<sign*(prev[1]-sample.absolute)<=2+32*(now-prev[0])):
                    if getattr(sample,"passed",False):
                        self.passes.append((now,i))
                        self.resolve(i,"pass",prev[0])
                    elif sign*(prev[1]-sample.absolute)>=3:
                        self.suggest(now,i,"pass")
                self.before = {k:v for k,v in self.before.items() if k[0]!=i}
            for k in line:
                key = i,k
                x,y = players[i][k]
                gap = sign*(x-sample.absolute)
                if key in self.recent:
                    continue
                if gap<-.65 and gap>=-18:
                    self.before[key] = now,sample.absolute,sample.identity,carrier
                    continue
                old = self.before.get(key)
                if (not old or gap<.65 or sign*(x-carrier[0])<.35
                        or abs(y-carrier[1])>8 or now<=old[0]):
                    continue
                if (old[2] is None and sample.identity is not None and now-old[0]<=.45
                        and 1<=sign*(old[3][0]-carrier[0])<=1+10*(now-old[0])
                        and abs(old[3][1]-carrier[1])<3):
                    self.suggest(now,i,"dribble")
                if old[2] is None or sample.identity!=old[2]:
                    # A brief missing ID is usable only for a continuous short carry.
                    if (sample.identity is not None or old[2] is None or now-old[0]>.45
                            or (carrier[0]-old[3][0])**2+(carrier[1]-old[3][1])**2
                            > (1+10*(now-old[0]))**2):
                        continue
                advance = sign*(old[1]-sample.absolute)
                if (not 1<=advance<=2+14*(now-old[0])
                        or sign*(old[3][0]-carrier[0])<.65):
                    continue
                if getattr(sample,"passed",False):
                    continue
                self.resolve(i,"dribble",old[0])
                self.events.append((now,i))
                self.recent[key] = now
                self.before.pop(key,None)
                self.marks.append(feet[key])


    def follow_shots(self,done,now):
        """Match a confirmed shot to measured line positions during its flight."""
        for stamp,attacker,_ in reversed(done):
            if not 0<=now-stamp<=3.5:
                continue
            i = 1 if attacker=="a" else 0
            if any(team==i and start==stamp for _,team,start in self.shots):
                continue
            path = self.path[i]
            start = next((p for p in path if p[0]==stamp),None)
            if not start or start[2]>=-.65:
                continue
            sign = self.source[1] if i==0 else -self.source[1]
            for t,x,gap,_,held in path:
                if (stamp<t<=stamp+1.6 and gap>.65
                        and 1<sign*(start[1]-x)<=2+45*(t-stamp)):
                    self.shot_seen[i] = now
                    if held or start[4]:
                        if not any(team==i and kind=="shot" and when>=stamp
                                   for when,team,kind in self.possible):
                            self.suggest(now,i,"shot")
                        continue
                    self.resolve(i,"shot",stamp)
                    self.shots.append((now,i,stamp))
                    break


# One record per attack, from ball position and visible players. Attacks whose
# end was not seen are kept apart and never counted as success or failure.
MIDFIELD = 60.   # metres from the attackers' own goal line
FINAL = 70.
MINIMUM = 3      # finished attacks before giving a verdict
AGAIN = 8.       # seconds; the ball out of the box and in again is still the same attack


def inside_box(x,y,side):
    """At least a metre inside the box attacked towards side."""
    return (x if side==1 else 105-x)>=89.5 and abs(y-34)<=19.16


def attack_text(stats,names):
    """How easily each team breaks through, in plain words."""
    groups = []
    for key,name in zip("ab",names):
        tried,entered = stats[f"serangan_dicoba_{key}"],stats[f"serangan_masuk_{key}"]
        shots = stats.get(f"tembakan_{key}_laga",0)
        shots = f"  ·  {shots} tembakan" if shots else ""
        heads = stats.get(f"sundulan_{key}_laga",0)
        shots += f"  ·  {heads} sundulan" if heads else ""
        duels = stats.get("sundulan_duel_laga",0) if key=="b" else 0
        shots += f"  ·  {duels} duel udara" if duels else ""
        if not tried:
            groups.append(name+" belum ada serangan"+shots)
            continue
        seconds,rate = stats[f"detik_ke_kotak_{key}"],stats[f"daya_tembus_{key}"]
        groups.append(f"{name} {entered} dari {tried} serangan"
                      +(f", {seconds:.0f} detik" if seconds!="" else "")
                      +(f" = {rate}" if rate else " (belum cukup data)")+shots)
    return "\n".join("Tembus ke kotak lawan    "+group for group in groups)


class Attack:
    def __init__(self,side,now,start,touches):
        self.side,self.began,self.start = side,now,start
        self.touches = list(touches)
        self.entered = self.ended = None
        self.result = ""
        self.ahead = []
        self.best = 0.
        self.wide = []      # metres from the attackers' own left touchline, before the box

    def note_place(self,x,y):
        if y is not None and not inside_box(x,y,self.side):
            self.wide.append(y if self.side==1 else 68-y)

    @property
    def across(self):
        return median(self.wide) if self.wide else None

    def votes(self,attacker):
        mine = sum(team==attacker for _,team in self.touches)
        return mine,len(self.touches)-mine

    def kind(self,direction):
        """Who had the ball decides whether this was an attack at all."""
        attacker = 0 if self.side==direction else 1
        mine,theirs = self.votes(attacker)
        # Losing the ball at the end is normal; never having it is not.
        last = max((i for i,(_,team) in enumerate(self.touches) if team==attacker),default=-1)
        if mine and last+1-mine<mine:
            return "serangan"
        return "sendiri" if theirs>=2 else "tak_pasti"

    @property
    def seconds(self):
        if self.start is not None and self.entered is not None:
            return self.entered-self.start

    @property
    def defenders(self):
        """Opponents between ball and goal just before the box entry."""
        if self.entered is None:
            return None
        near = [n for t,n in self.ahead if self.entered-1.2<=t<=self.entered+.4]
        return median(near) if near else None


def attempts(attacks,crossings):
    """How many attacks reached the box, and how many there were.

    attacks were followed from midfield; crossings are the times the ball was
    seen going into the box. After a corner, a throw-in or a replay only the
    crossing is seen, so one without an attack around it is an attack itself.
    """
    rows = [[a.began-1,a.ended+(AGAIN if a.result=="masuk" else 1),a.result=="masuk",a.result=="gagal"]
            for a in attacks]
    for t in sorted(crossings):
        row = max((r for r in rows if r[0]<=t<=r[1]),key=lambda r:r[0],default=None)
        if row is None:
            row = [t,t,True,False]
            rows.append(row)
        row[1],row[2] = max(row[1],t+AGAIN),True
    return sum(r[2] for r in rows),sum(r[2] or r[3] for r in rows)


def verdict(tried,entered,seconds,defenders):
    if tried<MINIMUM:
        return ""
    share = entered/tried
    if share>=.6 and (seconds is None or seconds<=9) and (defenders is None or defenders<=5):
        return "MUDAH"
    return "SULIT" if share<=.34 else "SEDANG"


class AttackTracker:
    def __init__(self):
        self.done = []
        self.waiting = []
        self.clear()

    def clear(self):
        self.active = None
        self.touches = deque()
        # No attack counts until the ball has been in midfield. This leaves out
        # goal kicks, corners, and replays shown after an interruption.
        self.middle = {1:None,-1:None}
        self.last = None     # last mapped ball: time, position
        self.back = None
        self.settled = None  # side of an attack that already reached the box
        self.inside = None

    def finish(self,result,now):
        attack,self.active = self.active,None
        self.back = None
        if attack:
            attack.result,attack.ended = result,now
            self.waiting.append(attack)

    def interrupt(self,now):
        """The view is gone; the attack has no known ending."""
        self.finish("putus",now)
        self.clear()

    def observe(self,tracker,sample,touch,entry,now,stop=False):
        """entry is the side of a box entry recorded at this moment, or None."""
        mode = tracker.orientation
        ready = bool(tracker.teams and (mode.manual or (mode.confirmed and not mode.conflict)))
        if ready:
            # Late touches still help to name the attacking team.
            for attack in [a for a in self.waiting if now-a.ended>=2.5 or stop]:
                self.waiting.remove(attack)
                if now-attack.ended<=300:
                    self.done.append((attack.ended,"a" if attack.side==tracker.direction else "b",
                                      attack.kind(tracker.direction),attack))
        if stop:
            self.interrupt(now)
            return
        while self.touches and now-self.touches[0][0]>4:
            self.touches.popleft()
        if touch is not None:
            self.touches.append((now,touch))
            if self.active:
                self.active.touches.append((now,touch))
            for attack in self.waiting:
                if attack.result=="masuk" and now-attack.ended<=2.5:
                    attack.touches.append((now,touch))
        if self.active and self.last and now-self.last[0]>6:
            self.interrupt(now)
        x = sample.absolute if sample.seen else None
        if entry is not None:
            self.enter(entry,now)
        if x is None:
            return
        previous,self.last = self.last,(now,x)
        # One stray reading must not start or end an attack.
        steady = previous and now-previous[0]<=1.2 and abs(x-previous[1])<=4+34*(now-previous[0])
        # A crossing hidden by players is still an entry once the ball is
        # clearly seen inside the box twice.
        side = 1 if x>52.5 else -1
        if sample.lateral is not None and inside_box(x,sample.lateral,side):
            first,self.inside = self.inside,self.inside or now
            if self.active and self.active.side==side and steady and first is not None and now-first>=.15:
                self.enter(side,first)
        else:
            self.inside = None
        for side in (1,-1):
            progress = x if side==1 else 105-x
            if progress<=MIDFIELD:
                if steady:
                    self.middle[side] = now
                    if self.settled==side:
                        self.settled = None
                if self.active and self.active.side==side:
                    if steady and self.back is not None:
                        self.finish("gagal",now)
                    else:
                        self.back = now
            elif self.active and self.active.side==side:
                self.back = None
                self.active.best = max(self.active.best,progress)
                self.active.note_place(x,sample.lateral)
                self.count_ahead(tracker,side,x,now)
            elif progress>=FINAL and steady and self.settled!=side and self.middle[side] is not None:
                if self.active:
                    self.finish("gagal",now)
                start = self.middle[side]
                self.active = Attack(side,now,start if start is not None and now-start<=12 else None,self.touches)
                self.active.note_place(x,sample.lateral)
                self.count_ahead(tracker,side,x,now)
        attack = self.active
        if not attack:
            return
        attacker = 0 if attack.side==tracker.direction else 1
        late = []
        for t,team in reversed(attack.touches):
            if team==attacker:
                break
            late.append(t)
        if len(late)>=3 and late[0]-late[-1]>=.8 and len(late)<len(attack.touches):
            self.finish("gagal",now)
            self.settled = attack.side
        elif now-attack.began>25:
            self.finish("gagal",now)
            self.settled = attack.side

    def enter(self,side,now):
        if self.settled==side or self.middle[side] is None:
            return
        if self.active is None or self.active.side!=side:
            if self.active:
                self.finish("gagal",now)
            start = self.middle[side]
            self.active = Attack(side,now,start if start is not None and now-start<=12 else None,self.touches)
        self.active.entered = max(now,self.active.began)
        self.finish("masuk",self.active.entered)
        self.settled = side

    def count_ahead(self,tracker,side,x,now):
        body = tracker.body
        view = body.pitch.view if body else None
        if view is None or not tracker.visible or not all(tracker.visible):
            return
        defender = 1 if side==tracker.direction else 0
        n = 0
        for team,u,v in tracker.feet():
            point = view.ground(u,v) if team==defender else None
            if point and side*(point[0]-x)>.5:
                n += 1
        self.active.ahead.append((now,n))

    def during(self,start,end,direction):
        """Real attacks that touch this period, for team a and team b."""
        found = {"a":[],"b":[]}
        for _,key,kind,attack in self.done:
            if kind=="serangan" and attack.began<=end and attack.ended>start:
                found[key].append(attack)
        for attack in self.waiting+([self.active] if self.active else []):
            if (attack.began<=end and (attack.ended is None or attack.ended>start)
                    and attack.kind(direction)=="serangan"):
                found["a" if attack.side==direction else "b"].append(attack)
        return found

    def stats(self,end):
        """Whole match, per attacking team. Unknown values stay empty."""
        result = {}
        for key in "ab":
            real = [a for t,k,kind,a in self.done if k==key and kind=="serangan" and t<=end]
            entered = [a for a in real if a.result=="masuk"]
            tried = len(entered)+sum(a.result=="gagal" for a in real)
            seconds = [a.seconds for a in entered if a.seconds is not None]
            defenders = [a.defenders for a in entered if a.defenders is not None]
            timed = len(seconds)
            seconds = median(seconds) if seconds else None
            defenders = median(defenders) if defenders else None
            result.update({f"serangan_dicoba_{key}":tried,f"serangan_masuk_{key}":len(entered),
                           f"serangan_putus_{key}":sum(a.result=="putus" for a in real),
                           f"detik_ke_kotak_{key}":"" if seconds is None else round(seconds,1),
                           f"detik_terukur_{key}":timed,
                           f"bek_menghadang_{key}":"" if defenders is None else round(defenders,1),
                           f"daya_tembus_{key}":verdict(tried,len(entered),seconds,defenders)})
        return result
