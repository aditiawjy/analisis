"""What the name plates tell: who shot, what the keeper did, and how each player does.

The game puts the keeper's name on the plate the moment a ball comes at him.
Right after a break it does so for a goal kick, which means the shot before it
went out. The left plate belongs to the side that attacks to the right, so the
two squads change places at half-time. The players' marks are an estimate from
what could be seen; a player seen too little gets none.
"""
import difflib
from collections import Counter, deque
from functools import lru_cache
from math import hypot, inf
from pathlib import Path
from statistics import median

from name_plates import everybody, listed, one_man, parts, spelled, spellings


KICK = 2.5          # seconds without plates before the keeper's name means a goal kick
AFTER = 60.         # seconds after a shot in which the restart still belongs to it
RUNNING = 12.       # seconds of play without a break after which an old shot is history
STAYS = 1.4         # seconds on the plate that mean the keeper has the ball
UNREAD = "?"        # a plate is up, but its name has not been read yet
BLINK = .3          # shorter than this the name says nothing by itself
NEAR = 19.          # metres; the ball was this close to goal when the keeper's name came up
MIDDLE = 16.        # metres beside the goal
BACKPASS = 2.5      # seconds a long ball back to the keeper takes
FAR = 20.           # metres from his goal line where it must have come from
OUTWARD = 7.        # metres it moved away from the goal in the second before the keeper's name; the known shots had 3 at most
ROLLS = 10.         # metres per second; a ball no faster than this rolls to him, the shots reached 12 to 30
TURNED = 30.        # seconds from the keeper's name to the corner or goal kick that follows
BEFORE,LATER = 3.,1.5   # seconds around the keeper's name in which the shot was made
SURE = 200          # votes, twenty pictures with a settled direction, before the plates tell it
LATE = 90.          # seconds in which an event may still get its names
SWITCH = .3         # seconds before the ball is away; then the plate already names the one who is to get it
SCORES = 25.        # metres from the goal line; further out, or beside the goal, the last one seen on the ball is not the scorer
ONCE = 3.           # seconds within which one team loses the ball only once
SPELL = 4.          # seconds between two touches that still belong together
ENOUGH = 10         # pictures on the ball before he may be called one of the best or the worst
# KOR - HUN, 30 December 2026: A. SZALAI was named 30 times and shot twice, but had no mark after 8 pictures on the ball.
SETTLED = 30        # pictures of a listed name with its number, after which odd readings of that number are his as well
LATELY = 15.        # match minutes in which somebody is said to go up or down
RISE,DROP = .5,-.3  # how much his mark changed in that time, goals not counted, before that is said
SQUAD_SEEN = 4      # players with a mark in both teams before these are compared
SOLO = 2            # men passed in one run with the ball before that is something special
ERRORS = "hilang","gagal","dilewati","ruang"
# 29 to 31 December 2026: 3 of 9 shots with nobody within 5 metres were goals, 2 of the 18 others. Few still, so it weighs little.
ROOM = 5.           # metres from the shooter to the nearest defender: he had room
RANGE = 20.         # metres from the goal; a shot from further out is let go on purpose
SAVES,LATER_SAVE = 3,.2     # that many count in full, and what every further one adds
GLANCE = 5          # pictures with the name of a listed keeper before he is shown, still without a mark
NAMED = 30,3        # pictures with his name, and times it came up, that are enough for a mark by themselves
GOOD,POOR = 7.,5.5
# Who is a defender is not shown. He is named time after time where his own goal is defended, a striker hardly ever.
PLACES = "naik","jaga"      # times he had the ball up front, and times he was the one defending near his own goal
GUARDS = 35.        # metres from his own goal to the ball while the rival has it
JOINS = 70.         # metres from his own goal to the ball while he has it himself
EPISODE,PICTURES = 8.,3     # seconds without it that make it another time, and pictures that prove one
DEFENDER = 3        # times defending there before he may be a defender
POSITIONS = Path(__file__).with_name("posisi.txt")      # where the listed players play
LETTERS = {"kiper":"k","belakang":"b","tengah":"t","depan":"d"}
WIDE = 18.          # metres from the middle of the pitch where a back on the flank mostly defends
SIDES = 40          # places kept for that
# CRO - ENG, 31 December 2026: LOVREN, MAGUIRE and VIDA were this near their goal in 42 to 63 of 100 places, J. GOMEZ
# in 29, seven midfielders in 25 at most and backs on the flank in 17 at most.
DEEP,CENTRAL = 20.,.4
APPEARS = 8         # times his name came up before that is believed; one place is kept for each
# A listed forward who only defends plays as a back today, and the other way round.
CHANGED = 5         # times at the one end and never at the other, while his team was there as often
# LIV - ATA and CRO - ENG, 31 December 2026: midfielders who defend a lot, FREULER 2 and 8, BARKLEY 1 and 6, were up
# front now and then; whoever never was is taken for a defender.
UP,SEEN = 3,4       # up front so many times as often as at the back; times before he may be in between
CORNER = 12.        # seconds after a corner of his team in which every tall defender is up front
# Keepers who do not wear number 1, as read in earlier matches.
KEEPERS = {(11,"BOUNOU"),(12,"S. GONDA"),(12,"TRUBIN"),(12,"WARD"),(13,"OCHOA"),(13,"ADRIAN"),(13,"J. PICKFORD"),(16,"M. MAIGNAN"),(16,"STANEK"),
           (21,"CHO HYUN WOO"),(22,"COSTA"),(23,"MARTINEZ"),(23,"SIMON"),(39,"S. SIRIGU"),(40,"B. LECOMTE"),(99,"G. DONNARUMMA")}

# What each thing adds to the 6 every player starts with.
WORTH = {"gol":1.5,"tepat":.4,"tembakan":.1,"operan":.06,"rebut":.25,"hilang":-.25,"tahan":.6,"kebobolan":-.4,"gagal":-.2,"dilewati":-.3,"ruang":-.2,"jebol":-.3,"lepas":-.3,
         "assist":.8,"umpan":.2,"buang":-.4,"hadang":.2,"lewat":.2,"solo":.2,
         "blok":.3,"blok_garis":.6}
WORDS = {"gol":"gol","tepat":"tembakan tepat","tahan":"penyelamatan","rebut":"rebut bola","operan":"operan sampai",
         "blok":"blok tembakan","blok_garis":"blok di garis gawang",
         "hilang":"kehilangan bola","kebobolan":"kebobolan","gagal":"gagal memotong operan","dilewati":"kali dilewati","jebol":"kebobolan","lepas":"gol di dekatnya",
         "assist":"assist","umpan":"umpan jadi tembakan","buang":"peluang bagus terbuang","hadang":"hadangan","ruang":"kali kasih ruang",
         "lewat":"lawan dilewati","solo":"kali lewati 2 lawan atau lebih sekaligus"}
ASTRAY = 20.        # metres from the middle of the goal; a ball that would cross the goal line there was a pass, not a shot
FLIGHT = .45        # seconds of its way that tell where it goes
HANDED = 1.         # seconds in which the name of the one who gets that pass comes up
FED = 6.            # seconds between the pass that reached the shooter and his shot
CHANCE = 11.        # metres from the goal; a shot from there that goes wide is a good chance thrown away
WON = 3.            # seconds around a stop in which the ball he won counts already
OFTEN = 2           # passes let by before that lowers his mark; one alone says nothing
CHECKED,TWICE = 25,5    # pictures with both names between two looks at the squads, and pictures in each of them that prove a mix-up


DEEDS = "tembakan","tepat","gol","dipotong","memotong","mematikan","gagal","dilewati","melewati"     # what is counted per player without a mark


@lru_cache(1)
def positions():
    """Letter of the position by name; by the bare last name as well when everybody of that name plays there.

    By number and name where the list gives a number: 9 ALVAREZ is a striker, 4 ALVAREZ a midfielder.
    """
    found,numbered,letter = {},{},None
    try:
        lines = POSITIONS.read_text(encoding="utf-8-sig").splitlines()
    except (OSError,UnicodeDecodeError):
        return found
    for line in map(str.strip,lines):
        if line.startswith("["):
            letter = LETTERS.get(line.strip("[] ").lower())
        elif line and line[0]!="#" and letter:
            number,_,name = line.upper().partition(" ")
            if number.isdigit():
                numbered[int(number),name] = letter
            else:
                found[line.upper()] = letter
    last = {}
    for name in listed()|set(found):
        # DIBUSZ stands in the list of names as well, and says nothing against D. DIBUSZ.
        if name in found or ". " in name:
            last.setdefault(parts(name)[1],set()).add(found.get(name))
            if " " in name and ". " not in name:
                last.setdefault(parts(name.split()[-1])[1],set()).add(found.get(name))      # BRUNO FERNANDES
    for name,letter in list(found.items()):
        if ". " in name and last[parts(name)[1]]=={letter}:
            found.setdefault(name.split(". ",1)[1],letter)
    return found|numbered


def listed_position(player):
    """Letter of the position of a player, number and name, or None when the list does not tell."""
    return positions().get(tuple(player)) or positions().get(player[1])


def stray(p,name):
    """Whether this is a player of the list, seen often, whose plate was read as nonsense this time.

    LIV - ATA, 31 December 2026: 72 J. ILICIC was read as MITEE, J. MICEE, J. MIDE, MIDST and J. WIS.
    """
    return (p["name"][0]==name[0] and p["name"][1] in spellings().get(name[0],()) and sum(p["names"].values())>=SETTLED
            and spelled(tuple(name))[1] not in listed())


def same(a,b,alike=.55):
    """One player, although one of the names was read slightly wrong."""
    return a[0]==b[0] and difflib.SequenceMatcher(None,a[1],b[1]).ratio()>=alike


class PlayerForm:
    def __init__(self):
        self.players = []        # name, squad, what he did
        self.mixed = False       # whether one man may be in the list twice
        self.minutes = deque(maxlen=800)    # time and match minute, as far as the clock was read
        self.left = 0            # the squad on the left plate
        self.doubt = 0           # names in a row that say the squads have changed places
        self.turned = set()      # who they are; one alone may be a rival with nearly the same name
        self.both = 0            # pictures with both names
        self.votes = [[0,0],[0,0]]   # per squad: pictures in which it was team a, team b
        self.facing = Counter()  # pictures in which two players were up together; they are of different teams, whatever else is wrong
        self.goal_kicks = set()  # players whose name came up at a goal kick
        self.shown = [None,None] # per squad: player on the plate
        self.unread = [None,None]    # per side: since when a name is up that is not read yet, and its plate
        self.changes = deque(maxlen=200)   # time, squad, player: when another name came up; None while it is not read
        self.last = None         # time of the last picture
        self.visible = None      # when a plate was last seen
        self.running = 0.        # since when there was no break
        self.trail = deque()     # time, ball in metres
        self.touch = None        # time, squad, player
        self.spell = None        # last touch: time, squad, how many in a row
        self.taken = None        # the other squad's first touch, not yet sure
        self.saves = {}          # (time, team) of a shot: what the plates say about it
        self.shooters = {}       # (time, team) of a shot: player
        self.passes = deque(maxlen=60)      # time, squad, who passed, who got it; the last two None when the other squad won the ball
        self.fed = {}            # (time, team) of a shot: whose pass it came from
        self.handed = set()      # (time, team) of what was taken for a shot and was the pass before it
        self.aims = {}           # (time, team) of a shot: metres from the middle of the goal to where its ball was going
        self.far = {}            # (time, team) of a shot: metres from the goal
        self.cuts = {}           # (time, team) of an interception: player whose pass it was, player who took it
        self.losses = {}         # (time, team) of a ball lost: player who lost it, player who won it
        self.stops = {}          # (time, team) of an attacker stopped: the defender who did it
        self.blocks = {}
        self.saba_id = None
        self.saba_active = False
        self.missed = {}         # (time, team) of a pass that went by a defender within reach: who he was
        self.beaten = {}         # (time, team) of an attacker who went past a defender: that defender
        self.marking = {}        # (time, team) of a goal: the rival's player nearest to the ball then
        self.roomy = {}          # (time, team) of a shot with nobody near: the rival's player nearest to the ball then
        self.runs = {}          # (time, team) of a run past defenders: who ran, and past how many
        self.nameless = []       # shots, interceptions and stops whose player is not known yet: time, what to try again
        self.open = None         # the keeper's name is up: time, squad that shoots, shooter, last ball in front of goal
        self.waiting = None      # a shot whose restart will tell: (time, team), keeper's name came up
        self.closed = deque(maxlen=8)      # keeper's names whose shot was not known yet
        self.extra = []          # shots only the plates show: time, team, distance
        self.struck = deque(maxlen=60)      # shots the ball showed: time, team
        self.unsure = deque(maxlen=20)      # named in front of his own goal, perhaps the keeper: time, player, last ball there, shooter
        self.cornered = {}       # per team: its last corner
        self.kicked = deque(maxlen=8)       # the last corners: time, team
        self.gone = deque(maxlen=200)       # when the plates disappeared
        self.ends = deque(maxlen=50)        # the same, when they came back, and where the ball was as the left side sees it, and who is left
        self.unseen_goals = {}   # (time, team) of a goal whose shot nobody saw: when the board showed it
        self.score = None        # goals of team a and b on the board, while it is known whose is whose
        self.began = None        # goals of the team named first and second when this match came on screen
        self.order = 1           # 1 when team a is named first, -1 when second
        self.count = 0
        self.log = deque(maxlen=200)       # time, text, for checking by hand

    # Who is who

    def index(self,name,squad):
        for i,p in enumerate(self.players):
            if p["squad"]==squad and (p["name"][0]==name[0] and name[1] in p["names"] or one_man(p["name"],tuple(name)) or stray(p,name)):
                p["names"][name[1]] = p["names"].get(name[1],0)+1
                p["numbers"][name[0]] = p["numbers"].get(name[0],0)+1
                self.settle_name(p)
                self.mixed = self.mixed or sum(p["names"].values())==SETTLED
                return i
        self.mixed = True
        self.players.append(dict(name=tuple(name),names={name[1]:1},numbers={name[0]:1},squad=squad,warna=[0,0],depth=deque(maxlen=200),episode={},sisi=[],tempat=[],pos=None,
                                 **dict.fromkeys((*WORTH,"sentuhan","times",*PLACES),0)))
        return len(self.players)-1

    def settle_name(self,p):
        """What was read most often is right; the first reading is often the worst."""
        number = max(p["numbers"],key=p["numbers"].get)
        most = max(p["names"],key=p["names"].get)
        # A number and name that are both in the list of spellings were hardly read by chance.
        listed = [n for n,count in p["numbers"].items() if 5*count>=p["numbers"][number] and spelled((n,most))[1] in spellings().get(n,())]
        number = max(listed,key=p["numbers"].get) if listed else number
        # Nonsense differs each time, so a name of the list needs no majority.
        proper = [n for n in p["names"] if spelled((number,n))[1] in spellings().get(number,())]
        if proper and 5*sum(p["names"][n] for n in proper)>=sum(p["names"].values()):
            most = max(proper,key=p["names"].get)
        right = spelled((number,most))
        # EA writes KANE where PES writes H. KANE.
        name = (number,most) if right[1].endswith(" "+most) and right[1] not in p["names"] else right
        if name!=p["name"]:
            p["name"],self.mixed = name,True

    def tidy(self):
        """Put players together that turn out to be one man, now that their names are known better."""
        while self.mixed:
            pair = next(((i,j) for j,q in enumerate(self.players) for i,p in enumerate(self.players[:j])
                         if p["squad"]==q["squad"] and (one_man(p["name"],q["name"]) or stray(p,q["name"]) or stray(q,p["name"]))),None)
            if pair is None:
                self.mixed = False
            else:
                self.join(*pair)

    def join(self,i,j):
        """Player j is player i, who comes before him in the list."""
        p,q = self.players[i],self.players.pop(j)
        for field in ("names","numbers"):
            for what,n in q[field].items():
                p[field][what] = p[field].get(what,0)+n
        for field in (*WORTH,"sentuhan","times",*PLACES):
            p[field] += q[field]
        p["depth"].extend(q["depth"])
        p["warna"] = [a+b for a,b in zip(p["warna"],q["warna"])]
        p["sisi"] = (p["sisi"]+q["sisi"])[-SIDES:]
        p["tempat"] = (p["tempat"]+q["tempat"])[-SIDES:]
        p["pos"] = p["pos"] or q["pos"]
        for what,last in q["episode"].items():
            p["episode"][what] = max(last,p["episode"].get(what,last))
        self.settle_name(p)
        new = lambda k:None if k is None else i if k==j else k-(k>j)
        at = lambda row,*places:row and tuple(new(x) if n in places else x for n,x in enumerate(row))
        facing,self.facing = self.facing,Counter()
        for pair,n in facing.items():
            a,b = map(new,pair)
            if a!=b:
                self.facing[min(a,b),max(a,b)] += n
        self.shooters = {shot:new(k) for shot,k in self.shooters.items()}
        self.fed = {shot:new(k) for shot,k in self.fed.items()}
        self.passes = deque((at(row,2,3) for row in self.passes),maxlen=self.passes.maxlen)
        self.stops = {stop:new(k) for stop,k in self.stops.items()}
        self.blocks = {shot:(new(k),kind,t) for shot,(k,kind,t) in self.blocks.items()}
        self.missed = {miss:new(k) for miss,k in self.missed.items()}
        self.beaten = {past:new(k) for past,k in self.beaten.items()}
        self.runs = {run:(new(k),n) for run,(k,n) in self.runs.items()}
        self.marking = {goal:new(k) for goal,k in self.marking.items()}
        self.roomy = {shot:new(k) for shot,k in self.roomy.items()}
        self.cuts = {cut:tuple(map(new,who)) for cut,who in self.cuts.items()}
        self.losses = {loss:tuple(map(new,who)) for loss,who in self.losses.items()}
        self.goal_kicks,self.turned = set(map(new,self.goal_kicks)),set(map(new,self.turned))
        self.shown = list(map(new,self.shown))
        self.changes = deque((at(row,2) for row in self.changes),maxlen=self.changes.maxlen)
        self.touch,self.taken,self.open = at(self.touch,2),at(self.taken,2),at(self.open,2)
        self.closed = deque((at(row,4) for row in self.closed),maxlen=self.closed.maxlen)
        self.unsure = deque((at(row,1,3) for row in self.unsure),maxlen=self.unsure.maxlen)

    def sort_out(self,names):
        """Part the squads anew when some names stand in both of them.

        UDI - MCI, 31 December 2026: opened a minute before half-time, when few names were known. The plates changed
        sides, every name that was new went to the wrong squad, and DE BRUYNE and MAHREZ were called players of Udinese.
        """
        men = {}
        for i,p in enumerate(self.players):
            met = any(self.facing[j,i] for j in men.get((p["name"],0),()))      # up together, so there are two of them
            men.setdefault((p["name"],int(met)),[]).append(i)
        seen = lambda i:sum(self.players[i]["names"].values())
        mixed = [who for who in men.values() if len({self.players[i]["squad"] for i in who})==2 and min(map(seen,who))>=TWICE]
        if not mixed or not any(names):
            return
        man = {i:name for name,who in men.items() for i in who}
        rivals = {name:Counter() for name in men}
        for (i,j),n in self.facing.items():
            if man[i]!=man[j]:
                rivals[man[i]][man[j]] += n
                rivals[man[j]][man[i]] += n
        # From the one named most often on, always the one who is tied most clearly to those already placed.
        size = lambda name:sum(map(seen,men[name]))
        place,left = {},{name for name in men if rivals[name]}
        while left:                 # groups that never met; the largest one counts
            group = {max(left,key=size):1}
            pull = lambda name:-sum(group.get(other,0)*n for other,n in rivals[name].items())
            while True:
                near = [name for name in left if name not in group and pull(name)]
                if not near:
                    break
                name = max(near,key=lambda n:abs(pull(n)))
                group[name] = 1 if pull(name)>0 else -1
            left -= set(group)
            place = max(place,group,key=lambda g:sum(map(size,g)))
        pull = lambda name:-sum(place.get(other,0)*n for other,n in rivals[name].items())
        for _ in range(20):
            wrong = [name for name in place if pull(name)*place[name]<0]
            if not wrong:
                break
            name = max(wrong,key=lambda n:abs(pull(n)))
            place[name] = -place[name]
        shown = next(((side,(name,0)) for side,name in enumerate(map(self.listed_as,names)) if (name,0) in place and (name,1) not in men),None)
        if len(place)<4 or shown is None:
            return
        # The squads keep their numbers where most names are right already.
        stay = sum(seen(i)*place[name]*(1 if self.players[i]["squad"]==0 else -1) for name in place for i in men[name])
        turn = 1 if stay>=0 else -1
        team = self.team(self.left)
        side,name = shown
        right = {i:int(who*turn<0) for name,who in place.items() for i in men[name]}
        left = int(place[name]*turn<0)^side
        if left==self.left and all(self.players[i]["squad"]==q for i,q in right.items()):
            return                  # only those who met nobody yet are left; they wait
        for i,q in right.items():
            self.players[i]["squad"] = q
        self.left = left
        # Which team a squad is was counted with the wrong names as well.
        votes = [[sum(p["warna"][k] for p in self.players if p["squad"]==q) for k in (0,1)] for q in (0,1)]
        if abs(votes[0][0]-votes[0][1]-votes[1][0]+votes[1][1])>=SURE:
            self.votes = votes
        elif team is not None and self.team(self.left)!=team:
            self.votes = self.votes[::-1]
        self.changes = deque(((t,q if i is None else self.players[i]["squad"],i) for t,q,i in self.changes),maxlen=self.changes.maxlen)
        # What was noted for a player of the wrong team belongs to somebody else.
        own = lambda i,key:i is None or self.key(self.players[i]["squad"])==key
        other = {"a":"b","b":"a"}
        for table in (self.shooters,self.fed,self.stops,self.missed,self.beaten):
            for event in [e for e,i in table.items() if not own(i,e[1])]:
                del table[event]
        for event in [e for e,(i,_) in self.runs.items() if not own(i,e[1])]:
            del self.runs[event]
        for event in [e for e,i in self.marking.items() if not own(i,other[e[1]])]:
            self.marking[event] = None
        for event in [e for e,i in self.roomy.items() if not own(i,other[e[1]])]:
            del self.roomy[event]
        for table,sides in ((self.cuts,(other,None)),(self.losses,(None,other))):
            for event,who in list(table.items()):
                keys = [event[1] if side is None else side[event[1]] for side in sides]
                table[event] = tuple(i if own(i,key) else None for i,key in zip(who,keys))
        self.passes.clear()
        self.shown,self.open,self.touch,self.taken,self.doubt = [None,None],None,None,None,0
        self.turned.clear()
        self.mixed = True
        self.tidy()

    def listed_as(self,name):
        """The name under which a player on the plate is kept, or None."""
        found = [p for p in self.players if name and p["name"][0]==name[0] and (name[1]==p["name"][1] or name[1] in p["names"])]
        return max(found,key=lambda p:sum(p["names"].values()))["name"] if found else None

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
        known = lambda q:listed_position(q["name"])
        if known(p) not in (None,"k"):
            return False                        # 91 D. ZAPATA is easily read as 1
        first = [k for k,q in enumerate(self.players) if q["squad"]==p["squad"] and q["name"][0]==1 and known(q) in (None,"k")]
        if first:
            return i in first
        depth = p["depth"]
        # A defender is shown there as well while a corner is cleared, but not time after time, and he goes up front.
        return (known(p)=="k" or i in self.goal_kicks or any(same(p["name"],k,.75) for k in KEEPERS)
                or p["times"]>=4 and not p["naik"] and len(depth)>=5 and median(depth)<=8 and sum(d<=12 for d in depth)>=.8*len(depth))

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

    def lost_ball(self,t,team,left):
        """That team (0 or 1) lost the ball, as counted for the team; its last touch was at the time left."""
        key = "ab"[team]
        if any(k==key and at!=t and abs(at-t)<=ONCE for at,k in self.losses):
            return True         # an interception is noted twice
        squad = self.squad(key)
        who = (None,None) if squad is None else (self.holder(left-SWITCH,squad),self.holder(t+SWITCH,1-squad))
        if any(i is not None for i in who):
            self.losses[t,key] = who
        return None not in who

    def stopped(self,t,team):
        """A defender of that team (0 or 1) stopped an attacker."""
        squad = self.squad("ab"[team])
        who = None if squad is None else self.holder(t,squad)
        if who is not None:
            self.stops[t,"ab"[team]] = who
        return who is not None

    def missed_by(self,t,team):
        """A pass went by a defender of that team (0 or 1) who could have cut it off."""
        squad = self.squad("ab"[team])
        who = None if squad is None else self.holder(t,squad)
        if who is not None:
            self.missed[t,"ab"[team]] = who
        return who is not None

    def beaten_by(self,t,team):
        """An attacker went past a defender of that team (0 or 1) who stood in his way."""
        squad = self.squad("ab"[team])
        who = None if squad is None else self.holder(t,squad)
        if who is not None:
            self.beaten[t,"ab"[team]] = who
        return who is not None

    def ran_past(self,began,t,team,many):
        """Somebody of that team (0 or 1) ran past so many defenders with the ball, if it was one man all the time."""
        squad = self.squad("ab"[team])
        who = None if squad is None else self.holder(t,squad)
        if who is None:
            return False
        first = self.holder(began+SWITCH,squad)
        between = {i for stamp,q,i in self.changes if q==squad and began+SWITCH<stamp<=t and i is not None}
        if first==who and between<={who}:
            self.runs[t,"ab"[team]] = who,many
        return True             # with two names it was a pass

    def aim(self,t,squad):
        """How far from the middle of the goal the ball was going, or None when too little of its way was seen."""
        way = [(x,y) if squad==self.left else (105-x,y) for stamp,x,y in self.trail if -.05<=stamp-t<=FLIGHT]
        if len(way)<3:
            return None
        (x,y),(ahead,beside) = way[0],way[-1]
        if hypot(ahead-x,beside-y)<1.5:
            return None
        return inf if ahead-x<=.5 else abs(y+(beside-y)/(ahead-x)*(105-x)-34)

    def follow_through(self,now):
        """AUS - KOR, 31 December 2026, 43:30: LEE KANG-IN passed to KIM SHIN-WOOK, who scored a second later.

        The pass was taken for the shot, so LEE got the goal. It went sideways, and KIM was named right after it.
        """
        for shot in self.struck:
            squad = self.squad(shot[1])
            if shot not in self.aims and squad is not None and FLIGHT<=now-shot[0]<=2.5:
                self.aims[shot] = self.aim(shot[0],squad)
        for shot,passer in list(self.shooters.items()):
            if (self.aims.get(shot) or 0)<ASTRAY or now-shot[0]<HANDED:
                continue
            squad = self.squad(shot[1])
            receiver = next((i for stamp,q,i in self.changes if q==squad and 0<stamp-shot[0]<=HANDED and i is not None),None)
            self.aims[shot] = None
            if receiver not in (None,passer) and not self.is_keeper(receiver):
                self.shooters[shot],self.fed[shot] = receiver,passer
                self.handed.add(shot)

    def follow_passes(self,now,results):
        """Whose pass led to a shot: the last one before it, when it went to the shooter."""
        self.follow_through(now)
        for (t,key),shooter in self.shooters.items():
            if (t,key) in self.fed or (t,key) not in results or not 0<=now-t<=LATE:
                continue
            stamp,squad,passer,receiver = next((row for row in reversed(self.passes) if row[0]<=t+.2),(-inf,)*4)
            if receiver==shooter and passer not in (None,shooter) and t-stamp<=FED:
                self.fed[t,key] = passer

    def conceded(self,now,results):
        """The game names the defender nearest to the ball; remember him for every goal, also one told late."""
        for (t,key),kind in results.items():
            if kind=="gol" and (t,key) not in self.marking and t<=now:
                squad = self.squad(key)
                who = None if squad is None else self.on_plate(t,1-squad)
                if who is not None:
                    self.marking[t,key] = who

    def left_free(self,now,stories):
        """Somebody shot from near with nobody close: that is up to the defender who was nearest."""
        for (t,key),story in stories.items():
            room = (story or {}).get("ruang")
            if room is None or room<ROOM or not story.get("sendiri") or (t,key) in self.roomy or not 0<=now-t<=LATE or self.far.get((t,key),inf)>RANGE:
                continue
            squad = self.squad(key)
            who = None if squad is None else self.on_plate(t,1-squad)
            if who is not None:
                self.roomy[t,key] = who

    def scorer(self,t,squad,seen):
        """Who made a goal whose shot was not seen: the last one named in front of the goal, or None.

        ARS - UDI, 34:26: LASAGNA took the ball into the box, went to the wing and lost sight; DE PAUL scored.
        BEL - SWE, 40:51: a goal from a corner, where the plate still told of ISAK. Who heads it in is not named before.
        """
        if any(0<=t-kicked<=CORNER and self.squad(key)==squad for kicked,key in self.kicked):
            return None
        end = next((e for e in self.ends if t-KICK<=e[0]<=seen and (e[1] is None or e[1]-e[0]>=KICK)),None)
        if end is None or end[2] is None:
            return None
        gone,_,(x,y),left = end
        if (105-x if squad==left else x)>SCORES or abs(y-34)>MIDDLE:
            return None
        shooter = self.on_plate(gone,squad)
        # Another one named before the board changed: it may have come from a free kick or penalty.
        if any(q==squad and gone+.1<stamp<=seen and i!=shooter for stamp,q,i in self.changes):
            return None
        return shooter

    def shot_by(self,t,key):
        squad = self.squad(key)
        seen = self.unseen_goals.get((t,key))
        shooter = None if squad is None else self.on_plate(t,squad) if seen is None else self.scorer(t,squad,seen)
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
        self.tidy()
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
                last = self.trail[-1] if self.trail and self.visible-self.trail[-1][0]<=1.5 else None
                self.ends.append([self.visible,None,last and last[1:],self.left])
            if stop:
                self.touch = self.taken = self.spell = None
            if self.visible is None or now-self.visible>=.6:
                self.shown,self.unread = [None,None],[None,None]
            return
        fresh = [name==UNREAD for name in names]
        names = [None if new else name for new,name in zip(fresh,names)]
        if all(names):
            self.both += 1
            if self.both%CHECKED==0:
                self.sort_out(names)
        settled = self.settle_sides(names)
        gap = None if self.visible is None else now-self.visible
        self.visible = now
        if self.ends and self.ends[-1][1] is None:
            self.ends[-1][1] = now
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
        up = []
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
            up.append(i)
            if direction:
                self.players[i]["warna"][side if direction==1 else 1-side] += 5 if sure else 1
            if len(up)==2 and up[0]!=i:
                self.facing[min(up),max(up)] += 1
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
            if depth is not None:
                self.players[i]["tempat"] = [*self.players[i]["tempat"],round(depth,1)][-SIDES:]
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
        self.follow_place(now,touch,ball)
        self.name_late(now)

    def before_goal(self,side,came):
        """How far the ball was from the goal line and the middle when the name came up, or None."""
        if self.rolled(side,came) or self.leaving(side,came):
            return None
        # Played back over a long way by his own side: TOR - RSO, 73:31, REMIRO dived at the feet of ZAZA.
        own = self.left if side==0 else 1-self.left
        if self.spell and self.spell[1]==own and self.spell[2]>=3 and 0<=came-self.spell[0]<=BACKPASS:
            place = next((x if side==0 else 105-x for t,x,_ in reversed(self.trail) if 0<=self.spell[0]-t<=.3),0.)
            if place>=FAR:
                return None
        # A spot in the goal mouth, while the ball itself is seen beside the goal: MEX - SCO, 69:01.
        last = [y for t,x,y in self.trail if t<=came+.1][-2:]
        if len(last)==2 and all(abs(y-34)>MIDDLE for y in last):
            return None
        return next(((d,abs(y-34)) for t,x,y in self.trail if -.2<=came-t<=1.2
                     and (d:=x if side==0 else 105-x)<=NEAR and abs(y-34)<=MIDDLE),None)

    def leaving(self,side,came):
        """The ball was on its way out from the goal when the name came up: he played it himself, or somebody cleared it.

        ENG - ARG, 31 December 2026, 56:25 and 64:46: from 9 to 22 and from 2 to 11 metres, both counted as shots.
        """
        run = [x if side==0 else 105-x for t,x,_ in self.trail if came-1.2<=t<=came+.1]
        return len(run)>=3 and run[0]<=min(run) and run[0]<=MIDDLE and run[-1]-run[0]>=OUTWARD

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
            self.ends[-1][0] += gap
        self.visible += gap
        self.running += gap
        self.unread = [None if w is None else (w[0]+gap,w[1]) for w in self.unread]
        self.trail = deque((t+gap,*place) for t,*place in self.trail)
        self.open,self.touch,self.taken,self.spell = (e and (e[0]+gap,*e[1:]) for e in (self.open,self.touch,self.taken,self.spell))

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
        self.cornered[key] = now
        self.kicked.append((now,key))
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
        """Passes that arrived, from one touch to the next. A ball lost needs more proof: see lost_ball."""
        squad = None if team is None else self.squad("ab"[team])
        if squad is None:
            return
        again = self.spell and self.spell[1]==squad and now-self.spell[0]<=1
        self.spell = now,squad,self.spell[2]+1 if again else 1
        if self.shown[squad] is None:
            return
        i = self.shown[squad]
        self.players[i]["sentuhan"] += 1
        last = self.touch if self.touch and now-self.touch[0]<=SPELL else None
        if last and last[1]!=squad:
            # One touch in a duel is not a ball won yet.
            if not self.taken or self.taken[1]!=squad or now-self.taken[0]>2:
                self.taken = now,squad,i
                return
        if last and last[1]==squad and last[2]!=i:
            self.players[last[2]]["operan"] += 1
            self.passes.append((now,squad,last[2],i))
        elif last and last[1]!=squad:
            self.passes.append((now,squad,None,None))
        self.taken = None
        self.touch = now,squad,i

    def follow_place(self,now,team,ball):
        """Who defends near his own goal, and who has the ball up front."""
        squad = None if team is None or ball is None else self.squad("ab"[team])
        if squad is None:
            return
        for mine,what in ((squad,"naik"),(1-squad,"jaga")):
            i = self.shown[mine]
            away = ball[0] if mine==self.left else 105-ball[0]
            if i is None or (away<JOINS if what=="naik" else away>GUARDS):
                continue
            if what=="naik" and 0<=now-self.cornered.get("ab"[team],-inf)<=CORNER:
                continue
            seen = self.players[i]["episode"]
            last,count = seen.get(what,(-inf,0))
            count = 1 if now-last>EPISODE else count+1
            seen[what] = now,count
            if count==PICTURES:
                self.players[i][what] += 1
                if what=="jaga":
                    self.players[i]["sisi"] = [*self.players[i]["sisi"],round(abs(ball[1]-34),1)][-SIDES:]

    def position(self,i):
        """k, b, t or d, and whether that is certain; None while nothing is known."""
        p = self.players[i]
        if self.is_keeper(i):
            return "k",True
        if p["pos"]:
            return p["pos"],True        # the user said so
        central = len(p["tempat"])>=APPEARS and not p["naik"] and sum(d<DEEP for d in p["tempat"])>=CENTRAL*len(p["tempat"])
        known = listed_position(p["name"])
        up,back = p["naik"],p["jaga"]
        if known:
            team = lambda what:sum(q[what] for q in self.players if q["squad"]==p["squad"])
            if known=="d" and not up and back>=CHANGED and team("naik")>=CHANGED:
                return "b",False
            if known=="b" and not back and up>=CHANGED and team("jaga")>=2*CHANGED:
                return "d",False
            if known=="t" and central:
                return "b",False
            return known,True
        if central:
            return "b",False
        if up>=2 and up>=UP*back:
            return "d",False
        if back>=DEFENDER and not up:
            return "b",False
        if back>=DEFENDER and len(p["sisi"])>=DEFENDER and median(p["sisi"])>=WIDE:
            return "b",False        # on the flank he goes up as often as he defends
        return ("t" if up+back>=SEEN else None),False

    def move(self,i):
        """The user clicks on a position: defender, midfielder, forward, and back to what the program thinks."""
        if not self.is_keeper(i):
            self.players[i]["pos"] = {None:"b","b":"t","t":"d"}.get(self.players[i]["pos"])

    def is_back(self,i):
        return self.position(i)[0]=="b"

    def backs(self):
        """The players who seem to be defenders: how often each was up front with the ball, the busiest first."""
        rows = [dict(team=self.key(p["squad"]),name=self.name(i),number=p["name"][0],up=p["naik"],back=p["jaga"])
                for i,p in enumerate(self.players)
                if (p["naik"] or p["jaga"]) and self.is_back(i)]
        return sorted((r for r in rows if r["team"]),key=lambda r:(-r["up"],r["name"]))

    # Kept when the program is closed and opened again

    def follow_board(self,score,order):
        """The score as it stands on the board; order is None while nobody knows whose colours those are."""
        if score:
            # A score still left from the match before is too high; the right one takes its place.
            self.began = tuple(score) if self.began is None else tuple(map(min,self.began,score))
        self.order = order or self.order
        self.score = dict(zip("ab",score[::order])) if order and score else None

    def dump(self):
        return dict(saba_id=self.saba_id,blocks=[[t,k,*v] for (t,k),v in self.blocks.items()],
                    began=self.began,minutes=list(self.minutes),left=self.left,votes=self.votes,facing=[[i,j,n] for (i,j),n in self.facing.items()],kicks=sorted(self.goal_kicks),
                    fed=[[t,k,i] for (t,k),i in self.fed.items()],
                    far=[[t,k,d] for (t,k),d in self.far.items()],
                    shooters=[[t,k,i] for (t,k),i in self.shooters.items()],
                    cuts=[[t,k,*who] for (t,k),who in self.cuts.items()],
                    losses=[[t,k,*who] for (t,k),who in self.losses.items()],
                    stops=[[t,k,i] for (t,k),i in self.stops.items()],
                    missed=[[t,k,i] for (t,k),i in self.missed.items()],
                    beaten=[[t,k,i] for (t,k),i in self.beaten.items()],
                    runs=[[t,k,i,n] for (t,k),(i,n) in self.runs.items()],
                    # A goal may only be told after the program was opened again.
                    changes=[row for row in self.changes if self.last is not None and self.last-row[0]<=LATE],last=self.last,
                    marking=[[t,k,i] for (t,k),i in self.marking.items()],
                    roomy=[[t,k,i] for (t,k),i in self.roomy.items()],
                    players=[dict(p,episode={},depth=list(p["depth"])[::-max(1,-(-len(p["depth"])//20))][::-1],numbers=list(p["numbers"].items())) for p in self.players])

    def load(self,data,at,key):
        """Put what was saved before what was seen since. at, key: new time and team of a saved one."""
        # Goals while the program was closed count, as he was seen before them. Older files do not tell.
        before = data.get("began",(0,0))
        if before:
            self.began = tuple(before) if self.began is None else tuple(map(min,self.began,before))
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
            for number,n in old.get("numbers",[[old["name"][0],sum(old["names"].values())]]):     # not in older files
                p["numbers"][number] = p["numbers"].get(number,0)+n
            self.settle_name(p)
            for field in (*WORTH,"sentuhan","times",*PLACES):
                if "losses" in data or field not in ("hilang","rebut"):       # older files counted twice as many
                    p[field] += old.get(field,0)        # an older file does not have them all
            p["depth"].extendleft(reversed(old["depth"]))
            p["sisi"] = [*old.get("sisi",()),*p["sisi"]][-SIDES:]
            p["tempat"] = [*old.get("tempat",()),*p["tempat"]][-SIDES:]
            p["pos"] = p["pos"] or old.get("pos")
            p["warna"] = [a+b for a,b in zip(p["warna"],old.get("warna",(0,0))[::1 if key("a")=="a" else -1])]
            place.append(i)
        facing = data.get("facing")
        if facing is None:          # older files only tell who came up at the same moment
            rows = [row for row in data.get("changes",()) if row[2] is not None]
            facing = [(a[2],b[2],1) for a,b in zip(rows,rows[1:]) if a[0]==b[0] and a[1]!=b[1]]
        for i,j,n in facing:
            i,j = place[i],place[j]
            if i!=j:
                self.facing[min(i,j),max(i,j)] += n
        self.votes = [[a+b for a,b in zip(self.votes[q],votes[q^turn])] for q in (0,1)]
        self.goal_kicks |= {place[i] for i in data["kicks"]}
        now,self.minutes = self.minutes,deque(maxlen=self.minutes.maxlen)
        for t,minute in [*((at(t),m) for t,m in data.get("minutes",())),*now]:
            self.follow_clock(t,minute)
        for t,k,i in data["shooters"]:
            self.shooters.setdefault((at(t),key(k)),place[i])
        for t,k,i in data.get("fed",()):
            self.fed.setdefault((at(t),key(k)),place[i])
        for t,k,d in data.get("far",()):
            self.far.setdefault((at(t),key(k)),d)
        for t,k,*who in data.get("cuts",()):        # not in older files
            self.cuts.setdefault((at(t),key(k)),tuple(None if i is None else place[i] for i in who))
        for t,k,*who in data.get("losses",()):
            self.losses.setdefault((at(t),key(k)),tuple(None if i is None else place[i] for i in who))
        for t,k,i in data.get("stops",()):
            self.stops.setdefault((at(t),key(k)),place[i])
        self.saba_id = data.get("saba_id") or self.saba_id
        for t,k,i,kind,contact in data.get("blocks",()):
            self.blocks.setdefault((at(t),key(k)),(place[i],kind,at(contact)))
        for t,k,i in data.get("missed",()):
            self.missed.setdefault((at(t),key(k)),place[i])
        for t,k,i in data.get("beaten",()):
            self.beaten.setdefault((at(t),key(k)),place[i])
        for t,k,i,n in data.get("runs",()):
            self.runs.setdefault((at(t),key(k)),(place[i],n))
        before = [(at(t),q^turn,None if i is None else place[i]) for t,q,i in data.get("changes",())]
        if before:
            before += [(at(data["last"]),q,None) for q in (0,1)]       # who was named since is not known
            self.changes = deque([*before,*self.changes],maxlen=self.changes.maxlen)
        for t,k,i in data.get("roomy",()):
            self.roomy.setdefault((at(t),key(k)),place[i])
        for t,k,i in data.get("marking",()):
            self.marking.setdefault((at(t),key(k)),place[i])
        self.tidy()

    # What to show

    def name(self,i):
        return self.players[i]["name"][1]

    def keepers(self,squad):
        """The keeper first; a plate misread as another number 1 must not get his saves."""
        return sorted((i for i,p in enumerate(self.players) if p["squad"]==squad and self.is_keeper(i)),
                      key=lambda i:-sum(self.players[i]["names"].values()))

    def keeper(self,key):
        """The name of a team's keeper, or None."""
        squad = self.squad(key)
        found = self.keepers(squad) if squad is not None else ()
        return self.name(found[0]) if found else None

    def marks(self,results):
        """Mark, team, name and what he did, best first, for everybody seen enough to be called good or poor."""
        return [(r["mark"],r["team"],r["name"],r["did"]) for r in self.roster(results) if r["sure"]]

    def most(self,results):
        """Per team the player with most shots on target, and the one with most balls lost and passes let through.

        Counted for the test in uji_tanda.py; neither the marks nor their weights matter here.
        """
        good,bad = Counter(),Counter()
        for shot,kind in results.items():
            i = self.shooters.get(shot)
            if i is not None and i<len(self.players) and kind in ("gol","ditangkap","ditepis"):
                good[i] += 1
        bad.update(loser for loser,_ in self.losses.values() if loser is not None)
        bad.update(self.missed.values())
        found = {}
        for word,count in (("tepat",good),("salah",bad)):
            for key in "ab":
                mine = [(n,self.name(i),self.players[i]["name"][0]) for i,n in count.items() if self.key(self.players[i]["squad"])==key]
                n,name,number = max(mine,key=lambda r:(r[0],r[1]),default=(0,"",0))
                found[f"{word}_terbanyak_{key}"] = f"{name} ({number}) {n}" if n else ""
        return found

    def roster(self,results):
        """Everybody whose name came up, best first and those without a mark last.

        results: (time, team) of every shot and what became of it. sure: the mark rests on more than a glimpse.
        """
        stopped = set(self.stops.values())
        done = [dict((k,p[k]) for k in (*WORTH,"sentuhan")) for p in self.players]
        keepers = {q:self.keepers(q) for q in (0,1)}
        self.add_events(done,results,keepers)
        against = [sum(kind=="gol" and self.squad(key)==1-q for (_,key),kind in results.items()) for q in (0,1)]
        if self.score:
            # CRO - ENG 2-2: nobody saw the shot, but it was a goal against all the same.
            # SRB - POR, 31 December 2026: 1-1 when it came on screen at 46:00. Who was to blame for that is not known.
            early = dict(zip("ab",(self.began or (0,0))[::self.order]))
            against = [self.score.get(k,0)-early.get(k,0) for k in (self.key(1),self.key(0))]
            for q in (0,1):
                for k in keepers[q][:1]:
                    done[k]["kebobolan"] = against[q]
        for goal,i in self.marking.items():
            if results.get(goal)=="gol":
                done[i]["lepas"] += 1
                done[i]["ruang"] -= self.roomy.get(goal)==i         # that is the same mistake
        rows = []
        for i,d in enumerate(done):
            sure = bool(d["sentuhan"]>=ENOUGH or d["gol"] or d["tepat"] or d["tahan"]+d["kebobolan"]>=2)
            p = self.players[i]
            named = sum(p["names"].values())>=NAMED[0] and p["times"]>=NAMED[1]
            seen = sure or named or i in stopped or any(d[k] for k in WORTH if k!="jebol")
            if self.is_back(i):
                d["jebol"] = against[p["squad"]]
            key = self.key(p["squad"])
            # A name that came up once and never had the ball may have been read wrong.
            # A keeper on the list is no such accident. KOL - LIV, 31 December 2026: ADRIAN came up once in twenty minutes.
            keeper = listed_position(p["name"])=="k" and sum(p["names"].values())>=GLANCE
            if key is None or not (seen or keeper) and d["sentuhan"]<2 and p["times"]<2:
                continue
            mark = round(min(10.,max(3.,6+worth(d))),1) if seen else None
            rows.append(dict(index=i,mark=mark,sure=sure,team=key,name=self.name(i),number=p["name"][0],
                             keeper=self.is_keeper(i),position=self.position(i),did=d))
        rows.sort(key=lambda r:(r["mark"] is None,-(r["mark"] or 0),-r["did"]["sentuhan"]))
        # A shirt number exists once in a team: the lesser known one is the same player read wrong.
        first = {}
        for r in sorted(rows,key=lambda r:(not r["sure"],-sum(self.players[r["index"]]["names"].values()))):
            first.setdefault((r["team"],r["number"]),r)
        return [r for r in rows if r["sure"] or first[r["team"],r["number"]] is r]

    def add_events(self,done,results,keepers,since=-inf):
        """Count for every player what he did since then, as far as its moment is kept."""
        for (t,key),kind in results.items():
            if t<since:
                continue
            i = self.shooters.get((t,key))
            if i is not None and i<len(done):
                done[i]["tembakan"] += 1
                done[i]["gol"] += kind=="gol"
                done[i]["tepat"] += kind in ("ditangkap","ditepis")
                done[i]["buang"] += kind=="melenceng" and self.far.get((t,key),inf)<=CHANCE
            i = self.roomy.get((t,key))
            if i is not None:
                done[i]["ruang"] += 1
            i = self.fed.get((t,key))
            if i is not None:
                done[i]["assist" if kind=="gol" else "umpan"] += 1
            squad = self.squad(key)
            if squad is not None and kind in ("gol","ditangkap","ditepis"):
                for k in keepers[1-squad][:1]:
                    done[k]["kebobolan" if kind=="gol" else "tahan"] += 1
        for (t,_),i in self.missed.items():
            done[i]["gagal"] += t>=since
        for (t,_),i in self.beaten.items():
            done[i]["dilewati"] += t>=since
        for (t,_),(i,n) in self.runs.items():
            if t>=since:
                done[i]["lewat"] += n
                done[i]["solo"] += n>=SOLO
        credited = []
        if self.saba_active:
            for shot,(i,kind,t) in self.blocks.items():
                if (results.get(shot) not in ("mental","tak_jelas") or
                        self.players[i]["squad"] != self.squad("b" if shot[1]=="a" else "a")
                        or self.is_keeper(i) or any(abs(t-at)<1 for at,_ in credited)):
                    continue
                credited.append((t,i))
                if t>=since:
                    done[i][kind] += 1
        def blocked(t,i):
            return any(who==i and abs(at-t)<=WON for at,who in credited)
        for (t,_),i in self.stops.items():
            if blocked(t,i):
                continue
            if t>=since and not any(winner==i and abs(at-t)<=WON for (at,_),(_,winner) in self.losses.items()):
                done[i]["hadang"] += 1
        for (t,_),(loser,winner) in self.losses.items():
            for i,what in ((loser,"hilang"),(winner,"rebut")):
                if i is not None and not (what=="rebut" and blocked(t,i)):
                    done[i][what] += t>=since
        for d in done:
            if d["gagal"]<OFTEN:
                d["gagal"] = 0

    def follow_clock(self,t,minute):
        """The match minute at that time. One that was read too high is dropped when the right one follows."""
        if minute is None:
            return
        while self.minutes and self.minutes[-1][1]>minute+1:
            self.minutes.pop()
        self.minutes.append((t,minute))

    def lately(self,results,rows=None):
        """Who goes up, goes down or keeps getting it wrong in the last minutes, the clearest first; None without a clock.

        A goal counts here as a shot on target and an assist as a pass that led to a shot: this is to be known
        before a goal, and a goal by itself would put its scorer on top. Passes have no moment and do not count.
        """
        if not self.minutes:
            return None
        begin = self.minutes[-1][1]-LATELY
        since = max((t for t,minute in self.minutes if minute<=begin),default=-inf)
        done = [dict.fromkeys(WORTH,0) for _ in self.players]
        self.add_events(done,results,{q:self.keepers(q) for q in (0,1)},since)
        found = []
        for r in self.roster(results) if rows is None else rows:
            did = done[r["index"]]
            did["tepat"] += did["gol"]
            did["umpan"] += did["assist"]
            did.update(gol=0,assist=0,kebobolan=0)
            change = round(worth(did),2)
            wrong = sum(did[k] for k in ERRORS)
            kind = "salah" if wrong>=OFTEN else "naik" if change>=RISE else "turun" if change<=DROP else None
            if kind:
                found.append(dict(kind=kind,team=r["team"],name=r["name"],number=r["number"],keeper=r["keeper"],change=change,wrong=wrong,did=did))
        # ENG - ARG, 31 December 2026: both keepers stood above everybody who had shot at them.
        return sorted(found,key=lambda r:(r["keeper"],-r["wrong"] if r["kind"]=="salah" else 0,-abs(r["change"]),r["name"]))

    def actions(self,results):
        """Per player with a known team: shots, those on target, goals, passes of his cut off, passes he cut off, attackers he stopped."""
        found = {}
        def add(i,*what):
            key = self.key(self.players[i]["squad"])
            if key is not None:
                row = found.setdefault(i,dict(team=key,name=self.name(i),number=self.players[i]["name"][0],place=self.position(i)[0],
                                              **dict.fromkeys(DEEDS,0)))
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
        for i in self.stops.values():
            add(i,"mematikan")
        for i in self.missed.values():
            add(i,"gagal")
        for i in self.beaten.values():
            add(i,"dilewati")
        for i,n in self.runs.values():
            add(i,*["melewati"]*n)
        return list(found.values())


def worth(did):
    """What all he did adds to his mark. A keeper who stops one shot after another does not go on rising as fast.

    ENG - ARG, 31 December 2026: both keepers stood at 10, the one who let in three as well.
    """
    more = max(0,did["tahan"]-SAVES)
    return sum(WORTH[k]*n for k,n in did.items() if k in WORTH)-more*(WORTH["tahan"]-LATER_SAVE)


def squads_text(rows,names):
    """Both teams by their players: the average mark with the best two, and who keeps getting it wrong."""
    marked = {key:[r for r in rows if r["team"]==key and r["mark"] is not None] for key in "ab"}
    if any(len(mine)<SQUAD_SEEN for mine in marked.values()):
        return ""
    teams,wrong = [],[]
    for key,mine in marked.items():
        best = sorted(mine,key=lambda r:-r["mark"])[:2]
        teams.append(f"{names[key]} {comma(sum(r['mark'] for r in mine)/len(mine))} (terbaik "+", ".join(f"{r['name']} {comma(r['mark'])}" for r in best)+")")
        most = max(mine,key=lambda r:sum(r["did"].get(k,0) for k in ERRORS))
        if sum(most["did"].get(k,0) for k in ERRORS)>=OFTEN:
            wrong.append(f"{names[key]} {most['name']} ("+", ".join(f"{most['did'][k]} {WORDS[k]}" for k in ERRORS if most["did"].get(k))+")")
    return "NILAI PEMAIN:  "+"   |   ".join(teams)+("\nSERING SALAH SELAMA LAGA:  "+"   |   ".join(wrong) if wrong else "")


def lately_words(r):
    """Why he goes up or down: 2 kehilangan bola, 1 kali dilewati."""
    keys = ERRORS if r["kind"]=="salah" else [k for k in WORDS if (WORTH[k]>0)==(r["change"]>0)]
    return ", ".join(f"{r['did'][k]} {WORDS[k]}" for k in keys if r["did"].get(k))


def lately_text(rows,names,most=2):
    """A line for those who go up, for those who go down and for those who keep getting it wrong; no line without anybody."""
    lines = []
    for kind,title in (("naik","NAIK"),("turun","TURUN"),("salah","SERING SALAH")):
        found = [f"{names[key]} "+", ".join(r["name"]+("" if kind=="salah" else f" {'+' if r['change']>0 else '-'}{comma(abs(r['change']))}")+f" ({lately_words(r)})" for r in mine)
                 for key in "ab" if (mine := [r for r in rows or () if r["kind"]==kind and r["team"]==key][:most])]
        if found:
            lines.append(f"{title} {LATELY:.0f} MENIT TERAKHIR:  {'   |   '.join(found)}")
    return "\n".join(lines)


def lately_list(rows,key,kind):
    """For the log: RABIOT (14) -0,5: 2 kehilangan bola."""
    return "; ".join(f"{r['name']} ({r['number']}) {r['change']:+.2f}: {lately_words(r)}" for r in rows or () if (r["team"],r["kind"])==(key,kind))


def standouts(rows,most=2):
    """Per team its best players and those who struggle, the clearest first."""
    return {key:([r for r in rows if r[1]==key and r[0]>=GOOD][:most],
                 [r for r in rows[::-1] if r[1]==key and r[0]<=POOR][:most]) for key in "ab"}


def ranked(rows,key,what):
    """A team's players who did this, the busiest first."""
    return sorted((r for r in rows if r["team"]==key and r.get(what)),key=lambda r:(-r[what],r["name"]))


def sharp(rows,least=2):
    """Per team the one with most goals, then most shots on target, once he hit the target twice."""
    found = (max((r for r in rows if r["team"]==key and r["tepat"]>=least),key=lambda r:(r["gol"],r["tepat"],r["tembakan"]),default=None) for key in "ab")
    return [r for r in found if r]


def walls(rows,least=2,backs=True):
    """Per team the defender, or else the midfielder or forward, who stopped most attackers, once he did it twice; cutting off passes decides between equals."""
    found = (max((r for r in rows if r["team"]==key and r["mematikan"]>=least and (r.get("place") in ("b",None))==backs),
                 key=lambda r:(r["mematikan"],r["memotong"]),default=None) for key in "ab")
    return [r for r in found if r]


def deeds_text(rows,names,least=2):
    """Who is sharp, who stops attackers, who shoots often and whose passes are often cut off, a line each; nothing before somebody did it twice.

    The game shows no positions, so the sharp one is whoever hits the target, mostly a striker.
    """
    lines,best = [],sharp(rows)
    if best:
        lines.append("PENYERANG TAJAM:  "+"   |   ".join(
            f"{names[r['team']]} {r['name']} {r['tembakan']} tembakan, {r['tepat']} tepat, {r['gol']} gol" for r in best))
    # AUS - KOR, 31 December 2026: LEE KANG-IN, a midfielder, was called the best defender.
    for title,backs in (("BEK JAGO",True),("RAJIN BERTAHAN",False)):
        if solid := walls(rows,backs=backs):
            lines.append(f"{title}:  "+"   |   ".join(
                f"{names[r['team']]} {r['name']} mematikan penyerang {r['mematikan']}x"+(f", memotong operan {r['memotong']}x" if r["memotong"] else "") for r in solid))
    for title,what in (("SERING MENEMBAK","tembakan"),("SERING DIPOTONG","dipotong"),("JAGO LEWATI LAWAN","melewati")):
        found = [f"{names[key]} {r['name']} {r[what]}x"+(f" ({r['tepat']} tepat)" if what=="tembakan" else "")
                 for key in "ab" for r in ranked(rows,key,what)[:1] if r[what]>=least and not (what=="tembakan" and r in best)]
        if found:
            lines.append(f"{title}:  {'   |   '.join(found)}")
    return "\n".join(lines)


def backs_text(rows,names,least=2,most=2):
    """Per team the defenders who join the attack, once somebody did it twice."""
    found = [names[key]+" "+", ".join(f"{r['name']} {r['up']}x" for r in up)
             for key in "ab" if (up := [r for r in rows if r["team"]==key and r["up"]>=least][:most])]
    return "BEK IKUT NAIK:  "+"   |   ".join(found) if found else ""


def backs_list(rows,key,up=True):
    """For the log: ROBERTSON (26) 4; FABINHO (3) 1. up=False: those never seen up front."""
    return "; ".join(f"{r['name']} ({r['number']})"+(f" {r['up']}" if up else "") for r in rows if r["team"]==key and bool(r["up"])==up)


def sharp_list(rows,key):
    """For the log: GIMENEZ (11) 3 tembakan, 2 tepat, 2 gol."""
    return "; ".join(f"{r['name']} ({r['number']}) {r['tembakan']} tembakan, {r['tepat']} tepat, {r['gol']} gol" for r in sharp(rows) if r["team"]==key)


def deeds_list(rows,key,what):
    """All of a team who did this, as in the log: KANE (9) 3; SILVA (10) 1."""
    return "; ".join(f"{r['name']} ({r['number']}) {r[what]}" for r in ranked(rows,key,what))


def marks_list(rows,key):
    """Everybody of a team with a mark, for the log: SILVA (10) 7,3; KANE (9) 5,0."""
    return "; ".join(f"{r['name']} ({r['number']}) {comma(r['mark'])}" for r in rows if r["team"]==key and r["mark"] is not None)


def position_text(row):
    """(b), (t) or (d) beside a name, (t?) when it is a guess, (K) for the keeper."""
    letter,sure = row["position"]
    return "" if letter is None else "(K)" if letter=="k" else f"({letter}{'' if sure else '?'})"


def comma(mark):
    return f"{mark:.1f}".replace(".",",")


def reasons(did):
    """What he did in a few words, that which counts most first. All his shots are told when some were not on target."""
    shots = [f"{did['tembakan']} tembakan"] if did["tembakan"]>did["gol"]+did["tepat"] else []
    known = sorted((k for k in WORDS if did.get(k)),key=lambda k:-abs(WORTH[k])*did[k])[:3-len(shots)]
    return ", ".join(shots+[f"{did[k]} {WORDS[k]}" for k in known])


def player_text(row,short=False):
    """One player in words: name, mark and the reasons that count most."""
    mark,_,name,did = row
    reasons = sorted((k for k in WORDS if did.get(k) and (WORTH[k]>0)==(mark>=6)),key=lambda k:-abs(WORTH[k])*did[k])[:2]
    why = ", ".join(f"{did[k]} {WORDS[k]}" for k in reasons)
    return f"{name} {f'{mark:.1f}'.replace('.',',')}"+(f" ({why})" if why and not short else "")
