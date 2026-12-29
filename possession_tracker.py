"""Team-relative ball events. Unobserved time never implies possession."""
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass
from math import hypot

from pitch_mapper import territory


@dataclass
class Sample:
    time: float
    dt: float
    seen: bool = False
    mapped: bool = False
    owner: int = -1
    reason: str = "Tidak diketahui"
    x: float = 0.
    zone: int = 0
    box: bool = False
    progress: float = 0.
    entry: bool = False
    exit: bool = False
    box_entry: bool = False
    counter: bool = False
    pressure: bool = False
    support: int = 0
    defenders: int = 0
    confidence: float = 0.
    absolute: float | None = None
    lateral: float | None = None
    identity: int | None = None
    pending_team: int = -1
    screen_owner: int = -1
    likely: int = -1       # estimate for the headline, never counted
    passed: bool = False
    confirmed_at: float | None = None
    foot_offset: tuple | None = None
    direction: int = 0
    defense: str = ""
    formation: tuple | None = None
    ball_speed: float | None = None
    player_speed: float | None = None
    close_opponent: bool = False
    supported_touch: int | None = None


def defensive_shape(players,side,direction):
    """Describe only the players visible in the defending third."""
    defenders = []
    attackers = 0
    for team,_,_,(x,y) in players:
        if relative(x,direction)>35:
            continue
        if team==side:
            defenders.append(y)
        else:
            attackers += 1
    if len(defenders)<2 or not attackers:
        return ""
    if attackers>len(defenders):
        return "Kalah jumlah"
    if len(defenders)<3:
        return ""
    defenders.sort()
    if max(b-a for a,b in zip(defenders,defenders[1:]))>=16:
        return "Indikasi celah"
    return "Melebar" if defenders[-1]-defenders[0]>32 else "Rapat"


def relative(x, sign):
    return x if sign==1 else 105-x


def nearby_team(point,feet,sizes):
    """Screen-space proximity is a display cue only, never credited control."""
    distances = [float("inf"),float("inf")]
    for i,x,y in feet:
        h = sizes.get((x,y))
        if h:
            distances[i] = min(distances[i],hypot(point[0]-x,point[1]-y-.46*h)/h)
    i = int(distances[1]<distances[0])
    if distances[i]<=.72 and distances[i]+.35<distances[1-i]<float("inf"):
        return i


class BallHolder:
    """Which team keeps the ball while it is briefly hidden.

    Only the time between two touches of the same team counts, passes between
    teammates included. A duel, a pause, or a longer gap ends it.
    """
    GAP = 1.5

    def __init__(self):
        self.touches = deque()      # time, team or None for a break, position

    def observe(self,now,team,x=None,stop=False):
        while self.touches and now-self.touches[0][0]>185:
            self.touches.popleft()
        if stop:
            if self.touches and self.touches[-1][1] is not None:
                self.touches.append((now,None,None))
        elif team is not None:
            self.touches.append((now,team,x))

    def during(self,times,end):
        """Team and position for each time, or None. Later touches stay unused."""
        rows = [r for r in self.touches if r[0]<=end]
        stamps = [r[0] for r in rows]
        found = []
        for t in times:
            i = bisect_left(stamps,t)
            if not 0<i<len(rows) or rows[i][1] is None or rows[i][1]!=rows[i-1][1] or rows[i][0]-rows[i-1][0]>self.GAP:
                found.append(None)
                continue
            (t0,team,x0),(t1,_,x1) = rows[i-1],rows[i]
            if x0 is None or x1 is None:
                x = x1 if x0 is None else x0
            else:
                x = x0+(x1-x0)*(t-t0)/(t1-t0)
            found.append((team,x))
        return found


class PossessionTracker:
    # A ball hidden right after a touch nearly always stays with that team.
    HIDDEN = 1.
    territory_fields = ("cakupan_wilayah_pct","kiri_pct","tengah_pct","kanan_pct",
                        "wilayah_a_pct","wilayah_b_pct","pertahanan_a","pertahanan_b")
    keys = ("penguasaan_pct","masuk_z3","keluar_z3","waktu_z3_d","masuk_kotak",
            "maju_m","mundur_m","bahaya_d","serangan_balik","tekanan_d")
    fields = ("status_bola","penguasa","zona","posisi_pct","keyakinan_bola",
              "bola_pct","peta_pct","penguasaan_valid_pct","posisi_kiri_pct","zona_kiri",
              "operan_a","operan_b","kontrol_langsung_pct","tim_kita","tim_lawan",
              "gawang_kita","area_kita","lokasi_bola","progres_kita_pct",
              "jarak_gawang_kita_m","jarak_gawang_lawan_m","situasi_area") + tuple(
                  f"{key}_{team}" for key in keys for team in ("a","b"))

    def __init__(self, our_direction=None):
        self.screen_touch = None
        self.last_touch = None      # time and team, until the ball is seen elsewhere
        self.our_direction = our_direction
        self.history = deque()
        self.carrier = self.pending = self.last_ball = self.control = None
        self.turnover = None
        self.entries = deque()
        self.advances = deque()
        self.held = 0.
        self.entry_ready = False

    def observe(self, tracker, now, dt, changed):
        body = tracker.body
        broken = body and getattr(body.ball,"discontinuity",False) is True
        if changed or broken or not body or body.shift is None or (self.history and now-self.history[-1].time>.55):
            self.turnover = None
            self.pending = self.last_ball = self.control = None
            self.entries.clear()
            self.advances.clear()
            self.held = 0.
            self.entry_ready = False
            dt = 0.
        s = Sample(now,dt)
        if self.our_direction or tracker.orientation.manual or (tracker.orientation.confirmed and not tracker.orientation.conflict):
            s.direction = tracker.direction
        previous_touch,self.screen_touch = self.screen_touch,None
        self.carrier = None
        if body:
            ball,view = body.ball,body.pitch.view
            speeds = tracker.screen_speeds
            if dt and len(speeds)>=4 and all(tracker.tracks):
                s.player_speed = sum(speeds)/len(speeds)
            s.seen,s.mapped = ball.measured,view is not None
            s.confidence = ball.confidence if s.seen else 0.
            pos = view.ground(*ball.point) if s.seen and view else None
            if pos:
                s.absolute,s.lateral = pos
            distinct = len(set(tracker.teams))==2
            if (dt and s.seen and s.confidence>=.8
                    and distinct and tracker.visible and all(tracker.visible)):
                # A screen-only estimate has no field coordinates. Never feed it
                # into attack, turnover or territorial possession counters.
                points = [(i,x,y) for i,group in enumerate(tracker.visible) for x,y in group]
                heights = {xy:h for xy,(_,h) in body.sizes.items()}
                near = nearby_team(ball.point,points,heights)
                if near is not None:
                    if pos is None:
                        s.reason = "Dekat "+tracker.teams[near]
                    bx,by = ball.point
                    feet = [(hypot(bx-x,by-y-.46*h)/h,x,y,h)
                            for i,x,y in points if i==near and (h:=heights.get((x,y),0))>0]
                    distance,x,y,h = min(feet)
                    identity = body.ids.get((x,y))
                    if identity is not None and distance<=.38:
                        offset = ((bx-x)/h,(by-y)/h-.46)
                        self.screen_touch = (now,near,identity,offset)
                        if previous_touch:
                            t,team,player,(u,v) = previous_touch
                            if (0<now-t<=.25 and team==near and identity==player
                                    and hypot(offset[0]-u,offset[1]-v)<=.22):
                                s.supported_touch = identity
                                if pos is None:
                                    s.screen_owner = near
            if view and distinct and tracker.visible and all(tracker.visible):
                players = [(i,x,y,p) for i,x,y in tracker.feet() if (p:=view.ground(x,y))]
                identities = {(x,y+.46*body.sizes[x,y][1]):identity
                              for (x,y),identity in body.ids.items() if (x,y) in body.sizes}
                s.formation = tracker.formation(players,identities,dt)
                if pos and len({r[0] for r in players})==2:
                    if s.direction and (pos[0]<35 or pos[0]>70):
                        side = int(relative(pos[0],s.direction)>70)
                        s.defense = defensive_shape(players,side,s.direction if side==0 else -s.direction)
                    self.assign(s,pos,players,tracker.direction,identities)
                    if s.reason in ("Diperebutkan","Bola bebas","Lintasan terputus"):
                        self.screen_touch = None
                    elif s.owner>=0 and self.screen_touch and self.screen_touch[1]!=s.owner:
                        self.screen_touch = None
                    if s.owner>=0:
                        self.confirm_pass(s,tracker.direction)
                        if self.history:
                            first = self.history[-1]
                            if (len(self.history)>=2 and not first.seen and 0<first.dt<=.22
                                    and first.reason=="Tidak diketahui" and s.identity is not None
                                    and self.history[-2].identity==s.identity):
                                first = self.history[-2]
                            if (first.pending_team==s.owner and first.owner<0 and first.dt
                                    and first.absolute is not None and 0<s.time-first.time<=.45
                                    and hypot(s.absolute-first.absolute,s.lateral-first.lateral)
                                    <=1+12*(s.time-first.time)):
                                self.credit(first,s,tracker.direction,"Kontrol terkonfirmasi")
            else:
                tracker.ground_tracks.clear()
        # A single missing detection may separate two measured touches.
        # Never assign ownership or time to the missing frame itself.
        if s.owner<0 and s.pending_team<0 and (s.seen or not self.pending or now-self.pending[1]>.35):
            self.pending = None
        self.record(s)

    def assign(self,s,pos,players,direction,identities=None):
        # Only the closest foot on each side matters for control and contests.
        nearest = [None,None]
        for team,x,y,p in players:
            candidate = (hypot(p[0]-pos[0],p[1]-pos[1]),team,x,y,p)
            if nearest[team] is None or candidate<nearest[team]:
                nearest[team] = candidate
        closest = min((r for r in nearest if r is not None),default=None)
        speed = 0.
        if self.last_ball:
            t,u,v = self.last_ball
            if 0<s.time-t<.5:
                speed = hypot(pos[0]-u,pos[1]-v)/(s.time-t)
                if speed<=32:
                    s.ball_speed = abs(pos[0]-u)/(s.time-t)
        self.last_ball = (s.time,*pos)
        if speed>32:
            self.control = self.turnover = self.pending = None
            self.entries.clear()
            self.advances.clear()
            self.held = 0.
            self.entry_ready = False
            s.reason = "Lintasan terputus"
            return
        if closest is None or closest[0]>2.8 or speed>18:
            s.reason = "Bola bebas"
            self.pending = None
            return
        distance,i,x,y,foot = closest
        identity = identities.get((x,y)) if identities else None
        offset = (pos[0]-foot[0],pos[1]-foot[1])
        prev = self.control
        # A short dribble can extend beyond reach for one step. Require the
        # same measured player and matching displacement, never just proximity.
        following = (prev and prev.owner==i and identity is not None and identity==prev.identity
                     and 0<s.time-prev.time<=.35 and prev.foot_offset
                     and hypot(offset[0]-prev.foot_offset[0],offset[1]-prev.foot_offset[1])<=1.)
        # Permit a second long stride only with a close screen-space match
        # and a separated opponent. The 2.8 m and speed limits still apply.
        supported = (self.screen_touch and self.screen_touch[:3]==(s.time,i,identity)
                     and hypot(*self.screen_touch[3])<=.27 and nearest[1-i]
                     and nearest[1-i][0]>=distance+1.5 and s.confidence>=.8)
        if distance>2.2 and not (following and (hypot(*prev.foot_offset)<=2.2 or supported)):
            s.reason = "Bola bebas"
            self.pending = None
            return
        if nearest[1-i] and nearest[1-i][0]<distance+.7:
            s.reason = "Diperebutkan"
            self.pending = None
            return
        same = (prev and prev.owner==i and s.time-prev.time<=.65
                and (identity is None or prev.identity is None or identity==prev.identity))
        # An isolated first touch is only decisive with strong ball evidence
        # and no nearby challenger. Otherwise require a second observation.
        isolated = (identity is not None and distance<=.85 and s.confidence>=.8
                    and s.ball_speed is not None and speed<=7 and nearest[1-i]
                    and nearest[1-i][0]>=3.5)
        if (identity is not None and s.supported_touch==identity and distance<=1.6
                and s.ball_speed is not None and speed<=12 and nearest[1-i]
                and nearest[1-i][0]>=distance+1.3):
            isolated = True
        if not same and not isolated and (not self.pending or self.pending[0]!=i or s.time-self.pending[1]>.45
                or (len(self.pending)>2 and self.pending[2] is not None and identity!=self.pending[2])):
            self.pending = (i,s.time,identity)
            s.pending_team = i
            s.identity = identity
            return
        # A different player must earn a new touch even after a confirmed
        # team-mate. Retain the ID when starting the next observation.
        self.pending = (i,s.time,identity)
        self.carrier = (x,y)
        s.close_opponent = bool(nearest[1-i] and nearest[1-i][0]<=4.)
        s.identity,s.foot_offset = identity,offset
        sign = direction if i==0 else -direction
        s.owner = i
        s.x = relative(pos[0],sign)
        s.zone = 1 if s.x<35 else 2 if s.x<70 else 3
        s.box = s.x>=88.5 and abs(pos[1]-34)<=20.16
        for j,u,v,p in players:
            depth = relative(p[0],sign)
            if j==i and (u,v)!=self.carrier and depth>=64 and hypot(p[0]-pos[0],p[1]-pos[1])<=30:
                s.support += 1
            if j!=i and depth>=83:
                s.defenders += 1

    @staticmethod
    def credit(r,s,direction,reason):
        r.owner,r.reason,r.confirmed_at = s.owner,reason,s.time
        r.x = relative(r.absolute,direction if s.owner==0 else -direction)
        r.zone = 1 if r.x<35 else 2 if r.x<70 else 3
        r.box = r.x>=88.5 and abs(r.lateral-34)<=20.16

    def confirm_pass(self,s,direction):
        """Only credit observed flight after a different teammate receives it."""
        prev = self.control
        if (not prev or s.owner<0 or prev.owner!=s.owner or s.identity is None
                or prev.identity is None or s.identity==prev.identity
                or not 0<s.time-prev.time<=1.6):
            return
        dx,dy = s.absolute-prev.absolute,s.lateral-prev.lateral
        length = hypot(dx,dy)
        if not 3<=length<=32*(s.time-prev.time):
            return
        flight = []
        gap = None
        for r in reversed(self.history):
            if r is prev:
                break
            # Allow one missed frame only when measured flight on both sides
            # supports the same pass. Never award time for an unseen ball.
            if (not r.seen and not gap and 0<r.dt<=.22 and flight
                    and r.reason in ("Tidak diketahui","Bola bebas") and r.owner<0):
                gap = r
                continue
            if (not r.dt or not r.seen or not r.mapped or r.absolute is None
                    or (r.reason!="Bola bebas" and r.pending_team!=s.owner)):
                return
            flight.append(r)
        if gap and (flight[-1].time>=gap.time or s.time-prev.time>.95):
            return
        # Require a coherent path between the passer and receiver, not a jump.
        last = 0.
        for r in reversed(flight):
            u,v = r.absolute-prev.absolute,r.lateral-prev.lateral
            along = (u*dx+v*dy)/length
            if abs(u*dy-v*dx)/length>2 or along<last-1 or along>length+1:
                return
            last = along
        s.passed = True
        for r in flight:
            self.credit(r,s,direction,"Operan")

    def estimate(self,s):
        """One clear touch, or a ball hidden for a moment, names a likely holder."""
        team = s.owner if s.owner>=0 else s.pending_team
        if team>=0:
            self.last_touch = s.time,team
        elif s.seen or not s.dt or self.last_touch and s.time-self.last_touch[0]>self.HIDDEN:
            self.last_touch = None
        if self.last_touch:
            s.likely = self.last_touch[1]

    def record(self,s):
        self.estimate(s)
        self.history.append(s)
        while self.history[0].time<s.time-185:
            self.history.popleft()
        if s.owner<0:
            return
        prev = self.control
        self.control = s
        if not prev or (s.time-prev.time>.85 and not s.passed):
            self.turnover = None
            self.advances.clear()
            self.entries.clear()
            self.held = 0.
            self.entry_ready = s.x<=68
            return
        if prev.owner!=s.owner:
            self.turnover = (s.time,s.x)
            self.advances.clear()
            self.held = 0.
            self.entry_ready = s.x<=68
            return
        delta = s.x-prev.x
        if abs(delta)>2+30*(s.time-prev.time):
            self.held = 0.
            self.advances.clear()
            self.turnover = None
            self.entry_ready = s.x<=68
            return
        s.progress = delta
        # Require a real retreat before another crossing counts as a new attack.
        if s.x<=68:
            self.entry_ready = True
        s.entry = self.entry_ready and prev.zone<3 and s.zone==3
        s.exit = prev.zone==3 and s.zone<3
        s.box_entry = s.box and not prev.box
        if s.entry:
            self.entry_ready = False
            self.entries.append((s.time,s.owner))
        if self.turnover and s.time-self.turnover[0]<=8 and s.x-self.turnover[1]>=18 and s.zone==3:
            s.counter = True
            self.turnover = None
        self.advances.append((s.time,delta))
        while self.advances and self.advances[0][0]<s.time-6:
            self.advances.popleft()
        while self.entries and self.entries[0][0]<s.time-30:
            self.entries.popleft()
        self.held = self.held+s.dt if s.zone==prev.zone==3 else 0.
        repeated = sum(i==s.owner for _,i in self.entries)>=2
        s.pressure = (s.zone==3 and s.support>=3 and s.defenders>=2
                      and (self.held>=5 or repeated) and sum(d for _,d in self.advances)>=3)

    def territory_stats(self,rows,seconds,end):
        # Only measured, mapped ball positions contribute, including loose balls.
        thirds = [0.,0.,0.]
        shapes = [Counter(),Counter()]
        direction = rows[-1].direction
        for s in rows:
            if not s.seen or not s.mapped or s.absolute is None or not s.dt:
                continue
            dt = min(s.dt,s.time-end+seconds)
            third = 0 if s.absolute<35 else 2 if s.absolute>70 else 1
            thirds[third] += dt
            if s.direction!=direction:
                direction = 0
            if s.defense and direction:
                shapes[int(relative(s.absolute,direction)>70)][s.defense] += dt
        total = sum(thirds)
        data = {"cakupan_wilayah_pct":round(100*total/seconds,1)}
        if total+1e-8<seconds*.5 or end-rows[-1].time>.55:
            return data
        for key,dt in zip(("kiri_pct","tengah_pct","kanan_pct"),thirds):
            data[key] = round(100*dt/total,1)
        if direction:
            for i,team in enumerate(("a","b")):
                own = thirds[0 if (direction==1)==(i==0) else 2]
                data[f"wilayah_{team}_pct"] = round(100*own/total,1)
                if shapes[i]:
                    label,duration = shapes[i].most_common(1)[0]
                    if duration+1e-8>=max(2.,own*.5) and duration>sum(shapes[i].values())*.5:
                        data[f"pertahanan_{team}"] = label
        return data

    def held_by(self,end,seconds=15):
        """Seconds each team was seen on the ball, to compare with goals later."""
        rows = [s for s in self.history if end-seconds<s.time<=end]
        return {f"pegang_bola_{key}":round(sum(s.dt for s in rows if s.owner==i),1) for i,key in enumerate("ab")}

    def metrics(self,seconds,end,teams,valid):
        rows = [s for s in self.history if end-seconds<s.time<=end]
        data = {"status_bola":"Data kurang","penguasa":"Tidak diketahui"}
        if self.our_direction and teams:
            data.update(tim_kita=teams[0],tim_lawan=teams[1],
                        gawang_kita="Kiri" if self.our_direction==1 else "Kanan")
        if not rows:
            return data
        if seconds in (15,30,60,120):
            data.update(self.territory_stats(rows,seconds,end))
        def duration(items):
            return sum(min(s.dt,s.time-end+seconds) for s in items)
        owned = [s for s in rows if s.owner>=0 and (s.confirmed_at is None or s.confirmed_at<=end)]
        total = duration(owned)
        direct = [r for r in owned if r.reason!="Operan"]
        data["kontrol_langsung_pct"] = min(100,round(100*duration(direct)/seconds,1))
        if direct:
            for i,team in enumerate(("a","b")):
                data[f"operan_{team}"] = sum(r.passed and r.owner==i for r in direct)
        for key,group in (("bola_pct",[s for s in rows if s.seen]),
                          ("peta_pct",[s for s in rows if s.mapped]),("penguasaan_valid_pct",owned)):
            data[key] = min(100,round(100*duration(group)/seconds,1))
        s = rows[-1]
        if end-s.time>.55:
            return data
        if s.absolute is not None:
            data.update(posisi_kiri_pct=round(s.absolute/1.05,1),zona_kiri=min(3,1+int(s.absolute//35)))
        if s.seen:
            data["keyakinan_bola"] = round(s.confidence,2)
        if not teams:
            return data
        known = s.owner>=0 and (s.confirmed_at is None or s.confirmed_at<=end)
        data["penguasa"] = teams[s.owner] if known else ("Bola bebas" if s.confirmed_at else s.reason)
        if known:
            data.update(zona=s.zone,posisi_pct=round(s.x/1.05,1))
        if self.our_direction and s.seen and s.mapped and s.absolute is not None and s.lateral is not None:
            data.update(territory(s.absolute,s.lateral,self.our_direction))
            area = data.get("area_kita")
            if area and known:
                situations = ("Penguasaan belakang","Build Up","Build Up","Transisi",
                              "Awal serangan","Potensi tekanan kita","Peluang kita")
                if s.owner==1:
                    situations = ("Bahaya di kotak kita","Ancaman lawan","Serangan lawan",
                                  "Transisi lawan","Build Up lawan","Build Up lawan","Penguasaan lawan")
                data["situasi_area"] = situations[area-1]
        if not valid or total+1e-8<seconds*.5:
            return data
        for i,team in enumerate(("a","b")):
            group = [r for r in owned if r.owner==i]
            values = (100*duration(group)/total,sum(r.entry for r in group),sum(r.exit for r in group),
                      duration([r for r in group if r.zone==3]),sum(r.box_entry for r in group),
                      sum(max(0,r.progress) for r in group),sum(max(0,-r.progress) for r in group),
                      duration([r for r in group if r.box]),sum(r.counter for r in group),
                      duration([r for r in group if r.pressure]))
            data.update({f"{k}_{team}":round(v,1) for k,v in zip(self.keys,values)})
        if not known:
            return data
        entries = []
        last = None
        for r in owned:
            if not r.dt or (last is not None and r.time-last>2):
                entries.clear()
            if r.entry:
                entries.append(r.owner)
            last = r.time
        if s.zone==1:
            state = "Possession"
        elif s.zone==2:
            state = "Build Up"
        elif sum(a!=b for a,b in zip(entries,entries[1:]))>=2:
            state = "Terbuka"
        elif s.pressure:
            if self.our_direction:
                state = "Tekanan kita" if s.owner==0 else "Tekanan lawan"
            else:
                state = "Tekanan "+teams[s.owner]
        elif not entries and max(r.x for r in owned)-min(r.x for r in owned)<5 and total>=seconds*.7:
            state = "Tertutup"
        else:
            state = "Sedang"
        data["status_bola"] = state
        return data
