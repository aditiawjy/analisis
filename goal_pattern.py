"""How a goal or a shot came about, from the way the ball, the attackers and the defenders moved.

The board shows a goal up to minutes later, so the last minutes are kept in metres. u is the
distance from the attackers' own goal line (the goal is at 105) and v the distance from their
own left touchline. The limits are parts of the pitch and speeds that a dribble cannot reach.
They were set by eye with the pictures of 31 recorded goals, and compared with 13 other shots.
"""
from bisect import bisect_left
from collections import Counter, deque
from math import hypot, isfinite
from statistics import median

from support import JOINED


SAME = 4.           # seconds between a goal and the shot it came from
STRAY = 6.          # metres; a single sighting this far off the path is not the ball
BACKWARD = 22.      # metres a second; no pass back is that fast
KEEP = 185.         # seconds; the board follows a goal by up to 150
AFTER = 1.5         # seconds after a shot before it is described
BACK = 12.          # seconds of play before it that belong to it
FLANK = 16.         # metres from a touchline: outside the penalty area
DEEP = 75.          # from here a ball from the flank is a cross
CENTRE = 12.        # metres beside the middle where a cross arrives
FLIGHT = 2.         # seconds a cross may take, and the time in which a long ball is measured
LONG = 16.          # metres forward within that time; the fastest dribbler makes about 9 a second,
QUICK = 11.         # so the ball also has to be faster than this, in a cross too
FAR = 20.           # metres; a shot from further out
FAST = 7.           # seconds from the halfway line to the shot
CORNER = 15.        # seconds after a corner
REBOUND = 6.        # seconds after another shot of the same team
CROWD,CLEAR = 3.,2.   # metres and seconds in which nobody else is near the shooter
FREE = 3.           # metres to the nearest opponent
RUNNERS = 3         # players of each team followed for a second before their runs are compared
FEW = 2             # defenders between ball and goal, the keeper left out
SPLIT = 12.         # metres of a shorter pass that takes out several defenders at once
PASSED = 2          # so many of them
RESET = 5.          # metres back from where a pass arrived: the attack was built up again
SOLO = 18.          # metres forward by one player with the ball
NET = 100.5         # from here, in front of the goal, the ball is as good as in it

SHORT = {"SEPAK POJOK":"sepak pojok","BOLA PANTUL":"bola pantul","UMPAN SILANG":"umpan silang",
         "UMPAN TEROBOSAN":"umpan terobosan","BOLA PANJANG":"bola panjang","TUSUKAN SAYAP":"tusukan dari sayap",
         "TEMBAKAN JAUH":"tembakan jauh","SERANGAN CEPAT":"serangan cepat","LEWAT TENGAH":"lewat tengah",
         "LEWAT SAYAP":"lewat sayap","LARI SENDIRI":"lari sendiri membawa bola","LOLOS":"lolos dari semua bek",
         "TENDANGAN BEBAS":"tendangan bebas langsung","UMPAN TENDANGAN BEBAS":"umpan tendangan bebas"}
FIELDS = ("jenis","sisi","cepat","penyerang_kotak","bek_kotak","bek_depan","ruang","lari_penyerang","lari_bek","garis_bek_3d","garis_bek","ikut_naik","jarak","samping")
SIDED = ("UMPAN SILANG","UMPAN TEROBOSAN","BOLA PANJANG","TEMBAKAN JAUH","LARI SENDIRI")


def half(values):
    return float(median(values)) if values else None


class GoalStory:
    def __init__(self):
        self.tape = deque()     # time, ball, players (team, x, y, identity), all people, where team a
                                # attacks if that is sure, the name plates left and right as numbers;
                                # None instead of players is a break
        self.done = {}          # (time, attacking team): the story of that shot
        self.goals = []         # time, attacking team, story
        self.free = None        # FreeKicks

    def observe(self,now,ball,players,people,stop=False,way=None,plates=(None,None)):
        if stop and self.tape and self.tape[-1][2] is None:
            return              # one row is enough for a whole break
        self.tape.append((now,None,None,(),way,(None,None)) if stop else (now,ball,tuple(players),tuple(people),way,tuple(plates)))
        while now-self.tape[0][0]>KEEP:
            self.tape.popleft()

    def follow(self,shots,corners,direction,now):
        """Describe each new shot once the ball has left the foot. shots: ShotTracker.done."""
        # A shot is often added during the replay, when the direction is in doubt again.
        direction = direction or self.noted()
        for t,key,distance in shots[-12:]:
            if direction and AFTER<=now-t<KEEP-BACK and (t,key) not in self.done:
                self.done[t,key] = self.describe(t,key,direction,distance,shots,corners)

    def goal(self,moment,key,direction,shots,corners):
        """The board gave this team a goal. Returns its story, or None when nothing was seen of it."""
        direction = direction or self.noted()
        known = lambda:[t for t,k in self.done if k==key and abs(t-moment)<=SAME]
        near = known()
        if not near and direction:
            # The goal itself may just have been counted as a shot that is not described yet.
            own = [s[0] for s in shots if s[1]==key and abs(s[0]-moment)<=SAME]
            # Without a shot the moment is only when the celebration began.
            kicked = self.kick(max(own,default=moment),key,direction)
            near = known() if not own else []
            if not near:
                others = [s for s in shots if s[1]!=key or s[0] not in own]
                moment = max(own,default=kicked)
                self.done[moment,key] = self.describe(kicked,key,direction,None,others,corners)
                near = [moment]
        moment = max(near,default=moment)
        if direction:
            self.arrive(moment,key,direction,shots,corners)
        story = self.done.get((moment,key))
        self.goals.append((moment,key,story))
        return story

    def passed(self,shot):
        """What was described as this shot was the pass before it, so nothing is known of where the shot came from."""
        story = self.done.get(shot)
        if story and story["jarak"] is not None:
            story["jarak"] = story["samping"] = story["ruang"] = None
            if story["jenis"]=="TEMBAKAN JAUH":
                story["jenis"] = self.plain(story["bek_depan"],story["cepat"],story["sisi"])

    @staticmethod
    def plain(left,quick,side):
        """How the attack went when nothing special made the chance."""
        return ("LOLOS" if left is not None and left<1 else "SERANGAN CEPAT" if quick is not None and quick<=FAST
                else "LEWAT TENGAH" if side=="tengah" else "LEWAT SAYAP")

    def noted(self):
        """Where team a attacked the last time that was sure."""
        return next((row[4] for row in reversed(self.tape) if row[4]),None)

    def arrive(self,moment,key,direction,shots,corners):
        """A shot read while a cross was still on its way says nothing about the cross."""
        path = [ball for _,ball,*_ in self.scene(moment,self.way(moment,key,direction)) if ball]
        if not path or path[-1][0]<DEEP or FLANK<path[-1][1]<68-FLANK:
            return
        later = self.kick(moment,key,direction)
        if later>moment:
            others = [s for s in shots if (s[0],s[1])!=(moment,key)]
            story = self.describe(later,key,direction,None,others,corners)
            if story and story["jenis"]=="UMPAN SILANG":
                self.done[moment,key] = story

    def swapped(self):
        """The user turned the direction round, so what was noted about it is wrong."""
        self.tape = deque((*row[:4],None,row[5]) for row in self.tape)

    def way(self,t,key,direction):
        """1 when this team attacked to the right at that time; the teams may have changed ends since."""
        direction = next((row[4] for row in reversed(self.tape) if row[0]<=t+.15 and row[4]),direction)
        return direction if key=="a" else -direction

    def kick(self,moment,key,direction):
        """The last time the ball was in play before it lay in the goal, or the moment itself."""
        # The break itself often begins at that very moment, and nothing can be seen through it.
        cut = next((row[0] for row in self.tape if row[2] is None and row[0]>=moment-1),float("inf"))
        moment,end = min(moment,cut-.2),min(moment+SAME,cut-.2)
        path = steady([(now,*ball) for now,ball,*_ in self.scene(end,self.way(moment,key,direction),end-moment+SAME+4) if ball])
        inside = lambda row:row[1]>=NET and abs(row[2]-34)<=6
        for before,after in zip(path[::-1][1:],path[::-1]):
            if inside(after) and not inside(before):
                # Along the goal line it came as a pass, not as the shot.
                return moment if before[1]>=NET else max(before[0],after[0]-1)
        return moment

    def scene(self,t,side,back=BACK):
        """What was seen before t, without breaks, as the attackers see the pitch, and the name on their plate.

        The left plate belongs to the team that attacks to the right.
        """
        rows = list(self.tape)
        turn = lambda x,y:(x,y) if side==1 else (105-x,68-y)
        found = []
        for now,ball,players,people,_,plates in reversed(rows[:bisect_left(rows,t+.15,key=lambda row:row[0])]):
            if now<t-back or players is None:
                break
            found.append((now,ball and turn(*ball),[(i,*turn(x,y),n) for i,x,y,n in players],[turn(*p) for p in people],plates[side!=1]))
        return found[::-1]

    def describe(self,t,key,direction,distance,shots=(),corners=()):
        team = "ab".index(key)
        rows = self.scene(t,self.way(t,key,direction))
        path = steady([(now,*ball) for now,ball,*_ in rows if ball])
        if len(path)>1 and thrown_back(*path[-2:]):
            # Something else was taken for the ball, and the shot was measured from there.
            wrong = path.pop()[0]
            rows = [(row[0],None,*row[2:]) if row[0]==wrong else row for row in rows]
            distance = hypot(105-path[-1][1],34-path[-1][2])
        cornered = any(k==key and 0<t-c<=CORNER for c,k in corners)
        if len(path)<3:
            # The ball is easily lost in the crowd, but where it came from is known.
            return dict.fromkeys(FIELDS)|dict(jenis="SEPAK POJOK",sisi="") if cornered else None
        middle = [now for now,u,_ in path if u<=52.5]
        quick = round(t-middle[-1],1) if middle else None
        # The ball often leaves the foot only after the moment noted for the shot.
        later = self.scene(t+.35,self.way(t,key,direction))
        flight = steady([(now,*ball) for now,ball,*_ in later if ball])
        distance = max((d for d in (distance,struck(flight,t,received(later,t))) if d is not None and isfinite(d)),default=None)
        kind,side = self.kind(path,rows,team,t,distance,
                              cornered,
                              any(k==key and 0<t-s<=REBOUND for s,k,_ in shots))
        duel = self.duel(rows,team,t)
        if not kind:
            kind = self.plain(duel["bek_depan"],quick,side)
        free = self.free.before(t,key) if self.free and kind not in ("SEPAK POJOK","BOLA PANTUL") else ""
        if free:                # the ball lay there, so neither the speed of the attack nor the room says anything
            kind,quick,duel["ruang"] = free,None,None
        _,u,v = path[-1]
        return dict(jenis=kind,sisi=side,cepat=quick,**duel,jarak=round(hypot(105-u,34-v) if distance is None else float(distance),1),
                    samping=round(abs(v-34),1))

    @staticmethod
    def kind(path,rows,team,t,distance,corner,rebound):
        """The last thing that made the chance, and from which side it came."""
        lane = lambda v:"kiri" if v<=FLANK+4 else "kanan" if v>=64-FLANK else "tengah"
        side = lane(half([v for _,u,v in path if 60<=u<=90] or [v for *_,v in path]))
        if corner:
            return "SEPAK POJOK",""
        if rebound:
            return "BOLA PANTUL",""
        wide = [(now,u,v) for now,u,v in path if now>=t-4 and u>=DEEP and not FLANK<v<68-FLANK]
        if wide and not flying(path,wide[-1]):
            left,x,v = wide[-1]
            arrived = [(now,hypot(u-x,w-v)) for now,u,w in path if now>left and u>=DEEP+8 and abs(w-34)<=CENTRE]
            if arrived:
                took,far = arrived[0][0]-left,arrived[0][1]
                return ("UMPAN SILANG" if took<=FLIGHT and far>=QUICK*took else "TUSUKAN SAYAP"),lane(v)
        if solo(path,rows,t):
            return "LARI SENDIRI",side
        found = through(path,rows,team,t)
        if found:
            return found[0],lane(found[1])
        if distance is not None and FAR<=distance:
            return "TEMBAKAN JAUH",side
        return "",side

    @staticmethod
    def duel(rows,team,t):
        """Attackers against defenders in the last second, and who ran faster before it."""
        last = [row for row in rows if row[0]>=t-1.2 and len(row[3])>=4]
        # Closer to the goal line a ball has passed everybody, also after a cross.
        still = [row for row in rows if row[0]>=t-2.5 and row[1] and row[1][0]<=93]
        box = lambda u,v:u>=88.5 and abs(v-34)<=20.16
        speeds,tracks = [[],[]],{}
        for now,_,players,*_ in rows:
            for i,u,v,n in players if now>=t-4 else ():
                if n is not None:
                    tracks.setdefault((i,n),[]).append((now,u))
        for (i,_),track in tracks.items():
            (a,u),(b,w) = track[0],track[-1]
            if b-a>=1 and len(track)>=5 and abs(w-u)<=9.5*(b-a):
                speeds[i!=team].append((w-u)/(b-a))
        # The runner that matters is easily lost, so a few others say nothing.
        known = min(map(len,speeds))>=RUNNERS
        found = dict(penyerang_kotak=half([sum(i==team and box(u,v) for i,u,v,_ in row[2]) for row in last]),
                     bek_kotak=half([sum(i!=team and box(u,v) for i,u,v,_ in row[2]) for row in last]),
                     bek_depan=half([n for row in still if (n := behind(row,team)) is not None]),
                     ruang=half([r for row in last if (r := room(row,team)) is not None]),
                     lari_penyerang=max(speeds[0]) if known else None,lari_bek=half(speeds[1]) if known else None,
                     garis_bek_3d=line(rows,team,t-3),garis_bek=line(rows,team,t),
                     ikut_naik=half([sum(i==team and u>=JOINED for i,u,v,_ in row[2]) for row in last]))
        return {**{k:None if v is None else round(float(v),1) for k,v in found.items()},"sendiri":alone(rows,t)}

    def stats(self,end):
        """Per team how its goals and its shots came about, the most frequent first."""
        result = {}
        for key in "ab":
            goals = Counter(s["jenis"] for t,k,s in self.goals if k==key and t<=end and s)
            shots = Counter(s["jenis"] for (t,k),s in self.done.items() if k==key and t<=end and s)
            result[f"pola_gol_{key}"],result[f"pola_tembakan_{key}"] = counted(goals),counted(shots)
        return result


def steady(path):
    """The way of the ball without single sightings of something else."""
    gap = lambda p,q:hypot(p[1]-q[1],p[2]-q[2])
    return [p for i,p in enumerate(path) if not (0<i<len(path)-1 and min(gap(p,path[i-1]),gap(p,path[i+1]))>
                                                 max(STRAY,gap(path[i-1],path[i+1])))]


def thrown_back(before,after):
    """Whether the ball would have gone back faster than anybody passes it, just before a shot."""
    far = hypot(after[1]-before[1],after[2]-before[2])
    return before[1]-after[1]>STRAY and far>BACKWARD*(after[0]-before[0])


def flying(path,spot):
    """Whether the ball only came past this spot, on its way from a pass played earlier."""
    before = next((p for p in reversed(path) if .3<=spot[0]-p[0]<=1.2),None)
    return before is not None and spot[1]-before[1]>4 and hypot(spot[1]-before[1],spot[2]-before[2])>=1.3*QUICK*(spot[0]-before[0])


def received(rows,t):
    """When the player who shot at t got the ball from another: his name came on the plate then."""
    names = [(row[0],row[4]) for row in rows if row[0]<=t+.05 and row[4] is not None]
    for (_,before),(now,name) in zip(names[::-1][1:],names[::-1]):
        if before!=name:
            return now if t-now<=1.5 else float("-inf")
    return float("-inf")


def struck(path,t,since=float("-inf")):
    """Metres from the goal where the ball that is flying at it was struck, or None.

    since: when the shooter's name came on the plate. What flew before that was the pass to him:
    NED 1-0 MAR, where a pass from 24 metres and the shot of Depay after it are one straight line.
    """
    j = len(path)-1
    if j<1 or path[j][0]<t-.3 or path[j][1]<DEEP:
        return None
    while j:
        (a,u,v),(b,w,z) = path[j-1],path[j]
        if w<=u or hypot(w-u,z-v)<QUICK*(b-a):
            break
        j -= 1
    began,u,v = path[j]
    if began<since:
        return None             # the name changes before the pass arrives, so nobody knows where he shot
    if j==len(path)-1 or u>=DEEP and not FLANK<v<68-FLANK:
        return None             # from beside the penalty area it is a cross
    return hypot(105-u,34-v)


def plate(rows,t):
    """The player on the attackers' name plate around that time: who has the ball."""
    seen = Counter(row[4] for row in rows if abs(row[0]-t)<=.35 and row[4] is not None)
    return seen.most_common(1)[0][0] if seen else None


def solo(path,rows,t):
    """The same name stayed on the plate while the ball went a long way forward at his feet."""
    name,start = plate(rows,t-.3),None
    if name is None:
        return False
    other = 0
    for row in reversed([row for row in rows if row[0]<=t]):
        # A plate read wrong once or twice is no other player.
        other = other+1 if row[4] not in (None,name) else 0 if row[4]==name else other
        if other>=3:
            break
        if row[4]==name:
            start = row[0]
    run = [p for p in path if start is not None and start<=p[0]<=t]
    for j in range(len(run)-1,0,-1):
        # He is named as soon as the pass to him is on its way.
        if any(.3<=run[j][0]-a<=FLIGHT and hypot(run[j][1]-u,run[j][2]-v)>=max(LONG,QUICK*(run[j][0]-a)) for a,u,v in run[:j]):
            run = run[j:]
            break
    return len(run)>=4 and run[-1][1]-run[0][1]>=SOLO


def retreat(us):
    """How far the ball went back at most."""
    peak,most = us[0],0.
    for u in us:
        peak = max(peak,u)
        most = max(most,peak-u)
    return most


def through(path,rows,team,t):
    """The last pass that brought the ball past the defence, and where it was played from."""
    def left(start,end):
        return half([n for row in rows if start<=row[0]<=end and (n := behind(row,team)) is not None])
    for j in range(len(path)-1,0,-1):
        b,w,z = path[j]
        if b>t-.5 or w<60 or retreat([u for now,u,_ in path[j:] if now<=t])>RESET:
            continue
        for a,u,v in path[:j]:
            took = b-a
            if a<t-6 or not .3<=took<=FLIGHT:
                continue
            far = hypot(w-u,z-v)
            if far<QUICK*took:
                continue
            after = left(b-.6,b+1.2)
            if w-u>=LONG:
                return "UMPAN TEROBOSAN" if after is not None and after<=FEW else "BOLA PANJANG",v
            before = left(a-.6,a+.2)
            name = plate(rows,a)
            if name is not None and name==plate(rows,b):
                continue        # he only pushed it ahead of himself
            if (far>=SPLIT and w-u>=SPLIT/2 and None not in (before,after)
                    and after<=1 and before-after>=PASSED):
                return "UMPAN TEROBOSAN",v
    return None


def behind(row,team):
    """Defenders between ball and goal. The keeper often has no team colour; standing in goal he is left out."""
    _,ball,players,people,*_ = row
    if not ball or len(people)<4:
        return None
    return sum(i!=team and u>ball[0]+.5 and not (u>=99 and abs(v-34)<=8) for i,u,v,_ in players)


def line(rows,team,t):
    """Metres from their goal line to the last four defenders seen around that time, without the keeper."""
    depths = []
    for now,_,players,*_ in rows:
        last = sorted((105-u for i,u,v,_ in players if i!=team and not (u>=99 and abs(v-34)<=8)))[:4]
        if abs(now-t)<=.45 and len(last)==4:
            depths.append(sum(last)/4)
    return half(depths)


def room(row,team):
    """Metres from the ball to the nearest opponent while an attacker has it.

    Beside the penalty area it is the one who crosses, not the one who shoots.
    """
    _,ball,players,*_ = row
    if not ball or not FLANK<ball[1]<68-FLANK:
        return None
    gap = lambda u,v:hypot(u-ball[0],v-ball[1])
    mates = [gap(u,v) for i,u,v,_ in players if i==team]
    rivals = [gap(u,v) for i,u,v,_ in players if i!=team]
    return min(rivals) if rivals and mates and min(mates)<=2.5 else None


def alone(rows,t):
    """Nobody but the shooter within CROWD metres of the ball in the last seconds; None when it was hardly seen.

    MAR - CZE, 23 December 2026: the defender at HLOZEK's side vanished behind him, and the next one was six metres away.
    """
    seen = [[p for p in row[3] if hypot(p[0]-row[1][0],p[1]-row[1][1])<=CROWD] for row in rows if t-CLEAR<=row[0]<=t+.3 and row[1] and row[3]]
    return max(map(len,seen))<=1 if len(seen)>=3 else None


def counted(kinds):
    return ", ".join(f"{SHORT[kind]} {n}" for kind,n in kinds.most_common())


def story_columns(story,attack,defence):
    """For the file of goals; the same columns also when nothing was seen."""
    return dict(cara_gol=story_text(story,attack or "penyerang",defence or "lawan"),
                **{f"gol_{field}":"" if not story or story.get(field) is None else story[field] for field in FIELDS})


def story_text(story,attack="penyerang",defence="lawan"):
    """The story in words, only with what was seen."""
    if not story:
        return ""
    kind,side = story["jenis"],story["sisi"]
    parts = [SHORT[kind]+(f" {side}" if side and "SAYAP" in kind else f" dari {side}" if side and kind in SIDED else "")]
    if story["cepat"] is not None and story["cepat"]<=FAST:
        parts.append(f"{story['cepat']:.0f} detik dari tengah lapangan")
    ours,theirs,left = story["penyerang_kotak"],story["bek_kotak"],story["bek_depan"]
    if left is not None and left<=1 and kind not in ("LOLOS","SEPAK POJOK","BOLA PANTUL","UMPAN SILANG","TENDANGAN BEBAS","UMPAN TENDANGAN BEBAS"):
        parts.append(f"bek {defence} "+("semua sudah terlewati" if left<1 else "tinggal 1"))
    elif ours:
        parts.append(f"{ours:.0f} penyerang lawan {theirs:.0f} bek di kotak")
    if story["ruang"] is not None and story["ruang"]>=FREE:
        parts.append(f"penembak bebas {story['ruang']:.0f} meter")
    a,b = story["lari_penyerang"],story["lari_bek"]
    if a is not None and b is not None and a>=4 and a-b>=2:
        parts.append(f"{attack} lari {a:.0f} m/detik, bek {defence} hanya {max(0,b):.0f}")
    return ", ".join(parts)
