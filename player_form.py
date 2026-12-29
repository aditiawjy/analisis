"""What the name plates tell: who shot, what the keeper did, and how each player does.

The game puts the keeper's name on the plate the moment a ball comes at him.
Right after a break it does so for a goal kick, which means the shot before it
went out. The left plate belongs to the side that attacks to the right, so the
two squads change places at half-time. The players' marks are an estimate from
what could be seen; a player seen too little gets none.
"""
import difflib
from collections import deque
from math import hypot, inf
from statistics import median


KICK = 2.5          # seconds without plates before the keeper's name means a goal kick
AFTER = 60.         # seconds after a shot in which the restart still belongs to it
RUNNING = 12.       # seconds of play without a break after which an old shot is history
STAYS = 1.4         # seconds on the plate that mean the keeper has the ball
UNREAD = "?"        # a plate is up, but its name has not been read yet
BLINK = .3          # shorter than this the name says nothing by itself
NEAR = 19.          # metres; the ball was this close to goal when the keeper's name came up
MIDDLE = 16.        # metres beside the goal
ROLLS = 10.         # metres per second; a ball no faster than this rolls to him, the shots reached 12 to 30
TURNED = 30.        # seconds from the keeper's name to the corner or goal kick that follows
BEFORE,LATER = 3.,1.5   # seconds around the keeper's name in which the shot was made
SURE = 200          # votes, twenty pictures with a settled direction, before the plates tell it
LATE = 90.          # seconds in which an event may still get its names
SWITCH = .3         # seconds before the ball is away; then the plate already names the one who is to get it
SPELL = 4.          # seconds between two touches that still belong together
ENOUGH = 10         # pictures on the ball before a player gets a mark
GOOD,POOR = 7.,5.5
# Keepers who do not wear number 1, as read in earlier matches.
KEEPERS = {(11,"BOUNOU"),(12,"S. GONDA"),(12,"TRUBIN"),(12,"WARD"),(13,"OCHOA"),(13,"J. PICKFORD"),(16,"M. MAIGNAN"),(16,"STANEK"),
           (21,"CHO HYUN WOO"),(22,"COSTA"),(23,"MARTINEZ"),(23,"SIMON"),(39,"S. SIRIGU"),(40,"B. LECOMTE"),(99,"G. DONNARUMMA")}

# What each thing adds to the 6 every player starts with.
WORTH = {"gol":1.2,"tepat":.6,"tembakan":.1,"operan":.06,"rebut":.25,"hilang":-.25,"tahan":.6,"kebobolan":-.4}
WORDS = {"gol":"gol","tepat":"tembakan tepat","tahan":"penyelamatan","rebut":"rebut bola","operan":"operan sampai",
         "hilang":"kehilangan bola","kebobolan":"kebobolan"}


DEEDS = "tembakan","tepat","gol","dipotong","memotong"     # what is counted per player without a mark


def same(a,b,alike=.55):
    """One player, although one of the names was read slightly wrong."""
    return a[0]==b[0] and difflib.SequenceMatcher(None,a[1],b[1]).ratio()>=alike


class PlayerForm:
    def __init__(self):
        self.players = []        # name, squad, what he did
        self.left = 0            # the squad on the left plate
        self.doubt = 0           # names in a row that say the squads have changed places
        self.turned = set()      # who they are; one alone may be a rival with nearly the same name
        self.votes = [[0,0],[0,0]]   # per squad: pictures in which it was team a, team b
        self.goal_kicks = set()  # players whose name came up at a goal kick
        self.shown = [None,None] # per squad: player on the plate
        self.unread = [None,None]    # per side: since when a name is up that is not read yet, and its plate
        self.changes = deque(maxlen=200)   # time, squad, player: when another name came up; None while it is not read
        self.last = None         # time of the last picture
        self.visible = None      # when a plate was last seen
        self.running = 0.        # since when there was no break
        self.trail = deque()     # time, ball in metres
        self.touch = None        # time, squad, player
        self.taken = None        # the other squad's first touch, not yet sure
        self.saves = {}          # (time, team) of a shot: what the plates say about it
        self.shooters = {}       # (time, team) of a shot: player
        self.cuts = {}           # (time, team) of an interception: player whose pass it was, player who took it
        self.nameless = []       # shots and interceptions whose player is not known yet: time, what to try again
        self.open = None         # the keeper's name is up: time, squad that shoots, shooter, last ball in front of goal
        self.waiting = None      # a shot whose restart will tell: (time, team), keeper's name came up
        self.closed = deque(maxlen=8)      # keeper's names whose shot was not known yet
        self.extra = []          # shots only the plates show: time, team, distance
        self.struck = deque(maxlen=60)      # shots the ball showed: time, team
        self.unsure = deque(maxlen=20)      # named in front of his own goal, perhaps the keeper: time, player, last ball there, shooter
        self.gone = deque(maxlen=200)       # when the plates disappeared
        self.count = 0
        self.log = deque(maxlen=200)       # time, text, for checking by hand

    # Who is who

    def index(self,name,squad):
        for i,p in enumerate(self.players):
            if p["squad"]==squad and same(p["name"],name):
                p["names"][name[1]] = p["names"].get(name[1],0)+1
                return i
        self.players.append(dict(name=tuple(name),names={name[1]:1},squad=squad,depth=deque(maxlen=200),
                                 **dict.fromkeys((*WORTH,"sentuhan","times"),0)))
        return len(self.players)-1

    def settle_sides(self,names):
        """The squads change places at half-time; known names show it. False while in doubt."""
        votes = []
        for side,name in enumerate(names):
            if not name:
                continue
            # KANE 10 and MANE 10 reach .71.
            found = [i for i,p in enumerate(self.players) if same(p["name"],name,.75)]
            squads = {self.players[i]["squad"] for i in found}
            if len(squads)==1:
                left = squads.pop()
                votes.append((left if side==0 else 1-left)==self.left)
                if not votes[-1]:
                    self.turned.add(found[0])
        if votes:
            self.doubt = 0 if any(votes) else self.doubt+1
        if not self.doubt:
            self.turned.clear()
        if self.doubt>=6 and len(self.turned)>=2:
            self.left,self.doubt = 1-self.left,0
            self.turned.clear()
            self.shown,self.open,self.touch,self.taken = [None,None],None,None,None
        return self.doubt==0

    def team(self,squad):
        """0 for team a, 1 for team b, None while it is not known."""
        lead = [v[0]-v[1] for v in self.votes]
        lead = lead[squad]-lead[1-squad]
        return None if lead==0 else int(lead<0)

    def key(self,squad):
        team = self.team(squad)
        return None if team is None else "ab"[team]

    def squad(self,key):
        return next((q for q in (0,1) if self.key(q)==key),None)

    def is_keeper(self,i):
        """Number 1, else the one whose name comes up at goal kicks or only near his own goal."""
        p = self.players[i]
        first = [k for k,q in enumerate(self.players) if q["squad"]==p["squad"] and q["name"][0]==1]
        if first:
            return i in first
        depth = p["depth"]
        # A defender is shown there as well while a corner is cleared, but not time after time.
        return (i in self.goal_kicks or any(same(p["name"],k,.75) for k in KEEPERS)
                or p["times"]>=4 and len(depth)>=5 and median(depth)<=8 and sum(d<=12 for d in depth)>=.8*len(depth))

    def direction(self):
        """+1 when team a attacks to the right, as the plates tell; None while that is a guess."""
        lead = [v[0]-v[1] for v in self.votes]
        lead = lead[self.left]-lead[1-self.left]
        return None if abs(lead)<SURE else 1 if lead>0 else -1

    def on_plate(self,t,squad):
        """The outfield player of a squad whose name was up at that moment."""
        rows = [i for stamp,q,i in self.changes if q==squad and stamp<=t+.1 and (i is None or not self.is_keeper(i))]
        return rows[-1] if rows else None

    def holder(self,t,squad):
        """Who of a squad was on the plate at that moment, or None for the keeper and right after a break."""
        rows = [(stamp,i) for stamp,q,i in self.changes if q==squad and stamp<=t]
        if not rows or rows[-1][1] is None or self.is_keeper(rows[-1][1]) or any(rows[-1][0]<gone<=t for gone in self.gone):
            return None
        return rows[-1][1]

    def cut(self,t,team,left):
        """A pass was cut off by that team (0 or 1); it had left the other side at the time left."""
        squad = self.squad("ab"[team])
        who = (None,None) if squad is None else (self.holder(left-SWITCH,1-squad),self.holder(t,squad))
        if any(i is not None for i in who):
            self.cuts[t,"ab"[team]] = who
        return None not in who

    def shot_by(self,t,key):
        squad = self.squad(key)
        shooter = None if squad is None else self.on_plate(t,squad)
        if shooter is not None:
            self.shooters.setdefault((t,key),shooter)
        return shooter is not None

    def name_late(self,now):
        """Early in a match the names, or whose plate is whose, become known only after the first events."""
        self.nameless = [(t,find,what) for t,find,what in self.nameless if now-t<=LATE and not find(*what)]

    # What happens

    def observe(self,now,names,direction,ball=None,touch=None,shots=(),stop=False,sure=True,frozen=False,plates=(None,None)):
        """names: number and name on the left and right plate, UNREAD, or None without a plate.

        direction: +1 when team a attacks to the right, 0 or None while unknown;
        sure: it is more than a guess. ball: metres; touch: team on the ball.
        plates: which plate it is, so that a name read later is not given to the one before it.
        frozen: the video itself stands still, so this is no break in the match.
        """
        self.follow(now,shots)
        gap,self.last = 0. if self.last is None else now-self.last,now
        if frozen:
            self.wait(gap)
            if not stop:
                return
            self.shown,self.unread = [None,None],[None,None]
        if stop or not any(names):
            if self.open and (stop or now-self.visible>=.6):
                self.close(self.visible,"putus")
            if self.visible is not None and (not self.gone or self.gone[-1]!=self.visible):
                self.gone.append(self.visible)
            if stop:
                self.touch = self.taken = None
            if self.visible is None or now-self.visible>=.6:
                self.shown,self.unread = [None,None],[None,None]
            return
        fresh = [name==UNREAD for name in names]
        names = [None if new else name for new,name in zip(fresh,names)]
        settled = self.settle_sides(names)
        gap = None if self.visible is None else now-self.visible
        self.visible = now
        if gap is None or gap>=KICK:
            self.running = now
        if self.waiting and now-max(self.running,self.waiting[0][0])>RUNNING:
            self.waiting = None
        if not settled:
            return
        if direction:
            right = self.left if direction==1 else 1-self.left        # the squad that is team a
            for squad in (0,1):
                self.votes[squad][int(squad!=right)] += 5 if sure else 1
        while self.trail and now-self.trail[0][0]>3:
            self.trail.popleft()
        if ball is not None:
            self.trail.append((now,*ball))
        restart = gap is not None and gap>=KICK
        for side in (0,1):
            squad = self.left if side==0 else 1-self.left
            if fresh[side]:
                if self.unread[side] is None or self.unread[side][1]!=plates[side]:
                    self.unread[side] = now,plates[side]
                    self.changes.append((now,squad,None))
                if self.open and self.open[1]==1-squad:
                    self.close(now,"diganti")
            if not names[side]:
                continue
            waited,self.unread[side] = self.unread[side],None
            came = waited[0] if waited and waited[1]==plates[side] else now
            if came!=now and (came,squad,None) in self.changes:
                self.changes.remove((came,squad,None))
            i = self.index(names[side],squad)
            depth = None if ball is None else ball[0] if side==0 else 105-ball[0]
            if depth is not None:
                self.players[i]["depth"].append(depth)
            if restart and depth is not None and 3<=depth<=8 and abs(ball[1]-34)<=12:
                self.goal_kicks.add(i)
            if i==self.shown[squad] and not restart:
                if waited:
                    self.changes.append((came,squad,i))
                continue
            before,self.shown[squad] = self.shown[squad],i
            self.changes.append((came,squad,i))
            self.players[i]["times"] += 1
            if self.open and self.open[1]==1-squad:
                self.close(now,"diganti")
            if not self.is_keeper(i):
                if before is not None and not restart and depth is not None and depth<=12:
                    self.unsure.append((came,i,self.before_goal(side,came),self.on_plate(came,1-squad)))
                continue
            if any(e[1]==i for e in self.unsure):
                self.recall(i)
            if restart:
                # Further out he takes a free kick or only stands nearest to the ball.
                if depth is None or depth<=10:
                    self.goal_kick(now,1-squad)
            elif before is not None:
                self.open = came,1-squad,self.on_plate(came,1-squad),self.before_goal(side,came)
        if self.open and now-self.open[0]>=STAYS+.6:
            self.close(now,"lama")
        self.follow_touch(now,touch)
        self.name_late(now)

    def before_goal(self,side,came):
        """How far the ball was from the goal line and the middle when the name came up, or None."""
        if self.rolled(side,came):
            return None
        return next(((d,abs(y-34)) for t,x,y in self.trail if -.2<=came-t<=1.2
                     and (d:=x if side==0 else 105-x)<=NEAR and abs(y-34)<=MIDDLE),None)

    def rolled(self,side,came):
        """A loose ball that he picks up: seen all the way to him, and slow.

        ENG - AUT, 38:15: lost in a tackle at the edge of the box. A ball that was out of
        sight for a moment may have been shot meanwhile, and who dribbles may still shoot.
        """
        if self.touch and self.touch[1]==(1-self.left if side==0 else self.left) and self.touch[0]>=came-1.2:
            return False
        run = [(t,x if side==0 else 105-x,y) for t,x,y in self.trail if came-1.2<=t<=came]
        if len(run)<4 or run[-1][0]<came-.45 or any(b[0]-a[0]>.45 for a,b in zip(run,run[1:])):
            return False
        return run[0][1]-run[-1][1]>=4 and all(hypot(c[1]-a[1],c[2]-a[2])<=ROLLS*(c[0]-a[0]) for a,c in zip(run,run[2:]))

    def wait(self,gap):
        """No time passes in the match while the video stands still."""
        if self.visible is None:
            return
        if self.gone and self.gone[-1]==self.visible:
            self.gone[-1] += gap
        self.visible += gap
        self.running += gap
        self.unread = [None if w is None else (w[0]+gap,w[1]) for w in self.unread]
        self.trail = deque((t+gap,*place) for t,*place in self.trail)
        self.open,self.touch,self.taken = (e and (e[0]+gap,*e[1:]) for e in (self.open,self.touch,self.taken))

    def follow(self,now,shots):
        """Take in the shots the ball itself showed."""
        for t,key,_ in shots[self.count:]:
            self.struck.append((t,key))
            squad = self.squad(key)
            if not self.shot_by(t,key):
                self.nameless.append((t,self.shot_by,(t,key)))
            if any(k==key and abs(t-stamp)<4 for stamp,k,_ in self.extra):
                continue        # found here first
            if not self.waiting or t>=self.waiting[0][0]:
                self.waiting = (t,key),False
            for event in list(self.closed):
                if event[1]==squad and -BEFORE<=t-event[0]<=LATER:
                    self.closed.remove(event)
                    self.judge((t,key),*event)
        self.count = len(shots)

    def recall(self,i):
        """What he did before it was clear that he is the keeper."""
        squad = self.players[i]["squad"]
        key = self.key(1-squad)
        for event in [e for e in self.unsure if e[1]==i]:
            self.unsure.remove(event)
            start,_,front,shooter = event
            shots = [s for s in (*self.struck,*((t,q) for t,q,_ in self.extra)) if s[1]==key and -BEFORE<=s[0]-start<=LATER]
            swapped = min((t for t,q,who in self.changes if q==squad and who not in (None,i) and t>start),default=inf)
            broken = min((t for t in self.gone if t>=start),default=inf)
            length = min(swapped,broken)-start
            if not shots and front and key and length>=BLINK:
                shots = [(start,key)]
                self.extra.append((start,key,hypot(*front)))
                if shooter is not None:
                    self.shooters[start,key] = shooter
            if not shots or self.saves.get(max(shots)) not in (None,"mental"):
                continue
            if length>=STAYS:
                self.saves[max(shots)] = "ditangkap"
            elif swapped<broken or self.saves.get(max(shots))=="mental":
                self.saves[max(shots)] = "ditepis"

    def goal_kick(self,now,squad):
        """The other side starts again from its goal line: the last shot went out."""
        self.log.append((now,"tendangan gawang",squad))
        if self.waiting and self.waiting[0][1]==self.key(squad) and now-self.waiting[0][0]<=AFTER:
            self.saves[self.waiting[0]] = "melenceng"
        else:
            self.unseen(now,squad,"melenceng",[e for e in self.closed if e[3]=="putus" and e[2]>=BLINK])
        self.waiting = None

    def unseen(self,now,squad,kind,events):
        """The ball was not seen in front of goal, but the restart tells it was a shot."""
        near = [e for e in events if e[1]==squad and 0<now-e[0]<=TURNED]
        if near and self.key(squad):
            start,_,_,_,shooter,distance = near[-1]
            self.closed.remove(near[-1])
            shot = start,self.key(squad)
            self.extra.append((*shot,distance))
            self.saves[shot] = kind
            if shooter is not None:
                self.shooters[shot] = shooter

    def corner(self,now,key):
        """A corner after a shot: the keeper or a defender turned the ball away."""
        self.log.append((now,"sepak pojok",key))
        if self.waiting and self.waiting[0][1]==key and 0<=now-self.waiting[0][0]<=AFTER:
            self.saves[self.waiting[0]] = "ditepis" if self.waiting[1] else "mental"
        else:
            # When play went on after a mere glimpse of his name, the corner came from something else.
            self.unseen(now,self.squad(key),"ditepis",[e for e in self.closed if e[3]=="putus" or e[2]>=.5])
        self.waiting = None

    def close(self,now,how):
        """The keeper's name is gone, or has been there long enough."""
        (start,squad,shooter,front),self.open = self.open,None
        length,key = now-start,self.key(squad)
        if key is None:
            return
        shots = [s for s in (*self.shooters,*((t,k) for t,k,_ in self.extra),*(self.waiting or ())[:1])
                 if s[1]==key and -BEFORE<=s[0]-start<=LATER]
        far = [hypot(x if squad!=self.left else 105-x,y-34) for t,x,y in self.trail if t<=start+.2]
        event = start,squad,length,how,shooter,far[-1] if far else 20.
        if not shots:
            if length<BLINK or not front:
                self.log.append((start,f"kiper {how} {length:.1f} bukan tembakan",squad))
                self.closed.append(event)
                return
            shots = [(start,key)]
            self.extra.append((start,key,hypot(*front)))
            if shooter is not None:
                self.shooters[start,key] = shooter
        self.judge(max(shots),*event)

    def judge(self,shot,start,squad,length,how,*_):
        self.log.append((start,f"kiper {how} {length:.1f}",squad))
        if how=="putus":
            self.waiting = shot,True        # what comes next tells: a goal, a corner or a goal kick
            if length>=STAYS:
                self.saves[shot] = "ditangkap"
            return
        self.saves[shot] = "ditangkap" if length>=STAYS else "ditepis"
        self.waiting = None

    def follow_touch(self,now,team):
        """Passes that arrived and balls that were lost, from one touch to the next."""
        squad = None if team is None else self.squad("ab"[team])
        if squad is None or self.shown[squad] is None:
            return
        i = self.shown[squad]
        self.players[i]["sentuhan"] += 1
        last = self.touch if self.touch and now-self.touch[0]<=SPELL else None
        if last and last[1]!=squad:
            # One touch in a duel is not a ball won yet.
            if not self.taken or self.taken[1]!=squad or now-self.taken[0]>2:
                self.taken = now,squad,i
                return
            self.players[last[2]]["hilang"] += 1
            self.players[self.taken[2]]["rebut"] += 1
        elif last and last[2]!=i:
            self.players[last[2]]["operan"] += 1
        self.taken = None
        self.touch = now,squad,i

    # Kept when the program is closed and opened again

    def dump(self):
        return dict(left=self.left,votes=self.votes,kicks=sorted(self.goal_kicks),
                    shooters=[[t,k,i] for (t,k),i in self.shooters.items()],
                    cuts=[[t,k,*who] for (t,k),who in self.cuts.items()],
                    players=[dict(p,depth=list(p["depth"])[-20:]) for p in self.players])

    def load(self,data,at,key):
        """Put what was saved before what was seen since. at, key: new time and team of a saved one."""
        votes = data["votes"] if key("a")=="a" else [v[::-1] for v in data["votes"]]
        turn = 0
        if self.players:
            pairs = [p["squad"]^old["squad"] for p in self.players for old in data["players"] if same(p["name"],old["name"])]
            lead = lambda v:v[0][0]-v[0][1]-v[1][0]+v[1][1]
            turn = int(sum(pairs)*2>len(pairs) if pairs else lead(votes)*lead(self.votes)<0)
        else:
            self.left = data["left"]
        place = []
        for old in data["players"]:
            i = self.index(tuple(old["name"]),old["squad"]^turn)
            p = self.players[i]
            for name,n in old["names"].items():
                p["names"][name] = p["names"].get(name,0)+n
            for field in (*WORTH,"sentuhan","times"):
                p[field] += old[field]
            p["depth"].extendleft(reversed(old["depth"]))
            place.append(i)
        self.votes = [[a+b for a,b in zip(self.votes[q],votes[q^turn])] for q in (0,1)]
        self.goal_kicks |= {place[i] for i in data["kicks"]}
        for t,k,i in data["shooters"]:
            self.shooters.setdefault((at(t),key(k)),place[i])
        for t,k,*who in data.get("cuts",()):        # not in older files
            self.cuts.setdefault((at(t),key(k)),tuple(None if i is None else place[i] for i in who))

    # What to show

    def name(self,i):
        names = self.players[i]["names"]
        return max(names,key=names.get)

    def marks(self,results):
        """Mark, team, name and what he did, best first, for everybody seen enough."""
        return [(r["mark"],r["team"],r["name"],r["did"]) for r in self.roster(results) if r["mark"] is not None]

    def roster(self,results):
        """Everybody whose name came up, best first and those without a mark last.

        results: (time, team) of every shot and what became of it.
        """
        done = [dict((k,p[k]) for k in (*WORTH,"sentuhan")) for p in self.players]
        keepers = {q:[i for i,p in enumerate(self.players) if p["squad"]==q and self.is_keeper(i)] for q in (0,1)}
        for (t,key),kind in results.items():
            i = self.shooters.get((t,key))
            if i is not None and i<len(done):
                done[i]["tembakan"] += 1
                done[i]["gol"] += kind=="gol"
                done[i]["tepat"] += kind in ("ditangkap","ditepis")
            squad = self.squad(key)
            if squad is not None and kind in ("gol","ditangkap","ditepis"):
                for k in keepers[1-squad][:1]:
                    done[k]["kebobolan" if kind=="gol" else "tahan"] += 1
        rows = []
        for i,d in enumerate(done):
            seen = d["sentuhan"]>=ENOUGH or d["gol"] or d["tepat"] or d["tahan"]+d["kebobolan"]>=2
            key = self.key(self.players[i]["squad"])
            # A name that came up once and never had the ball may have been read wrong.
            if key is None or not seen and d["sentuhan"]<2 and self.players[i]["times"]<2:
                continue
            mark = round(min(10.,max(3.,6+sum(WORTH[k]*d[k] for k in WORTH))),1) if seen else None
            rows.append(dict(index=i,mark=mark,team=key,name=self.name(i),number=self.players[i]["name"][0],
                             keeper=self.is_keeper(i),did=d))
        rows.sort(key=lambda r:(r["mark"] is None,-(r["mark"] or 0),-r["did"]["sentuhan"]))
        # A shirt number exists once in a team: the lesser known one is the same player read wrong.
        first = {}
        for r in rows:
            first.setdefault((r["team"],r["number"]),r)
        return [r for r in rows if r["mark"] is not None or first[r["team"],r["number"]] is r]

    def actions(self,results):
        """Per player with a known team: shots, those on target, goals, passes of his cut off, passes he cut off."""
        found = {}
        def add(i,*what):
            key = self.key(self.players[i]["squad"])
            if key is not None:
                row = found.setdefault(i,dict(team=key,name=self.name(i),number=self.players[i]["name"][0],**dict.fromkeys(DEEDS,0)))
                for name in what:
                    row[name] += 1
        for shot,kind in results.items():
            if shot in self.shooters:
                add(self.shooters[shot],"tembakan",*(("tepat",) if kind in ("gol","ditangkap","ditepis") else ()),
                    *(("gol",) if kind=="gol" else ()))
        for passer,taker in self.cuts.values():
            if passer is not None:
                add(passer,"dipotong")
            if taker is not None:
                add(taker,"memotong")
        return list(found.values())


def standouts(rows,most=2):
    """Per team its best players and those who struggle, the clearest first."""
    return {key:([r for r in rows if r[1]==key and r[0]>=GOOD][:most],
                 [r for r in rows[::-1] if r[1]==key and r[0]<=POOR][:most]) for key in "ab"}


def ranked(rows,key,what):
    """A team's players who did this, the busiest first."""
    return sorted((r for r in rows if r["team"]==key and r[what]),key=lambda r:(-r[what],r["name"]))


def sharp(rows,least=2):
    """Per team the one with most goals, then most shots on target, once he hit the target twice."""
    found = (max((r for r in rows if r["team"]==key and r["tepat"]>=least),key=lambda r:(r["gol"],r["tepat"],r["tembakan"]),default=None) for key in "ab")
    return [r for r in found if r]


def deeds_text(rows,names,least=2):
    """Who is sharp, who shoots often and whose passes are often cut off, a line each; nothing before somebody did it twice.

    The game shows no positions, so the sharp one is whoever hits the target, mostly a striker.
    """
    lines,best = [],sharp(rows)
    if best:
        lines.append("PENYERANG TAJAM:  "+"   |   ".join(
            f"{names[r['team']]} {r['name']} {r['tembakan']} tembakan, {r['tepat']} tepat, {r['gol']} gol" for r in best))
    for title,what in (("SERING MENEMBAK","tembakan"),("SERING DIPOTONG","dipotong")):
        found = [f"{names[key]} {r['name']} {r[what]}x"+(f" ({r['tepat']} tepat)" if what=="tembakan" else "")
                 for key in "ab" for r in ranked(rows,key,what)[:1] if r[what]>=least and not (what=="tembakan" and r in best)]
        if found:
            lines.append(f"{title}:  {'   |   '.join(found)}")
    return "\n".join(lines)


def sharp_list(rows,key):
    """For the log: GIMENEZ (11) 3 tembakan, 2 tepat, 2 gol."""
    return "; ".join(f"{r['name']} ({r['number']}) {r['tembakan']} tembakan, {r['tepat']} tepat, {r['gol']} gol" for r in sharp(rows) if r["team"]==key)


def deeds_list(rows,key,what):
    """All of a team who did this, as in the log: KANE (9) 3; SILVA (10) 1."""
    return "; ".join(f"{r['name']} ({r['number']}) {r[what]}" for r in ranked(rows,key,what))


def marks_list(rows,key):
    """Everybody of a team with a mark, for the log: SILVA (10) 7,3; KANE (9) 5,0."""
    return "; ".join(f"{r['name']} ({r['number']}) {comma(r['mark'])}" for r in rows if r["team"]==key and r["mark"] is not None)


def comma(mark):
    return f"{mark:.1f}".replace(".",",")


def reasons(did):
    """What he did in a few words, that which counts most first."""
    known = sorted((k for k in WORDS if did[k]),key=lambda k:-abs(WORTH[k])*did[k])[:3]
    return ", ".join(f"{did[k]} {WORDS[k]}" for k in known)


def player_text(row,short=False):
    """One player in words: name, mark and the reasons that count most."""
    mark,_,name,did = row
    reasons = sorted((k for k in WORDS if did[k] and (WORTH[k]>0)==(mark>=6)),key=lambda k:-abs(WORTH[k])*did[k])[:2]
    why = ", ".join(f"{did[k]} {WORDS[k]}" for k in reasons)
    return f"{name} {f'{mark:.1f}'.replace('.',',')}"+(f" ({why})" if why and not short else "")
