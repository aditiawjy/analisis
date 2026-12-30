"""Where a team is easy to score against: open space, its keeper, its defence.

Signals name such a moment while it happens, or a weakness once it is clear.

Team "a" and "b" always name the defending team here. These are plain counts of
what was seen, not a forecast. In 47 stored minutes 27% of the attacks with room
around the ball ended in a shot, against 8% of the closely marked ones; that was
18 shots in all. An attacker with at most one defender left in front of him was
seen 9 times, and 5 times a shot followed at once. Whether these signs also lead
to goals is tested by cek_peluang.py.
"""
from bisect import bisect_right
from collections import deque
from math import hypot
from statistics import median

from defense_grade import defence_grades
from possession_tracker import relative


NEAR,FAR = 6.,32.   # metres from the goal line between which room is measured
ROOM = 3.           # metres to the nearest opponent; more is loose marking
ALONE = 4.          # the same, for the message while it happens
ATTACKS = 6         # measured attacks before judging the space
LOOSE = .85         # share of them with room; 61% is normal
STILL = .7          # once found it stays above this share, or it would come and go
SHOWN = 8.          # seconds that a newly found weakness stays on the screen
THROUGH = 8.,40.    # metres from the goal line between which defenders can be left behind
WIDE = 20.          # metres beside the middle; further out defenders inside still cover the goal
CHASE = 5.          # metres the ball may roll ahead of the attacker who chases it
LEFT = 1            # defenders still in front of the ball, without the keeper
RACE = 8.,45.       # metres from the goal line between which defenders can be outrun
RACING = 5.         # metres a second towards the goal; the ball beside a jogging player is slower
HELD = 1.5          # metres to a defender who has the ball himself
ASIDE = 22.         # metres beside the middle
KEEPS = 3.          # seconds a side still counts as having the ball after its last touch, unless the other side takes it
AGAIN = .6          # seconds between two touches that prove it; a single one is often a shirt read wrong
TIMES = 3           # so often in a match is a weakness
TRIED = 4           # finished attacks before an attack can be called stuck
STUCK,FREED = .2,.34    # share of them reaching the box, or ending in a shot; 59% is normal.
                        # 1 of 4 was over with the next attack in most logged matches.
SPACE,KEEPER,DEFENCE,BEHIND = "ruang kosong","kiper","bek","bek ketinggalan"
BLOCKED = "serangan buntu"
OUTRUN = "kalah lari"
KICK = "tendangan bebas"


class WeakSpots:
    def __init__(self):
        self.attacks = []       # time, defending team, median room in metres
        self.goals = []         # time, team that conceded
        self.history = deque()  # time, signs of a, signs of b; as shown then
        self.beaten = []        # time, team whose defenders were left behind
        self.last_space = {}
        self.told = None        # when an attacker had room, his team, metres
        self.through = None     # when an attacker got through, his team, defenders left
        self.race = None        # when the defence was outrun, the attacking team, defenders left
        self.kick = None        # when a free kick lay near the goal, the attacking team, metres
        self.touch = None       # the last touch seen: time, team
        self.has = None         # the side that has the ball or just played it: time of its last touch, team
        self.known = set()      # team and sign that were announced
        self.stuck = {}         # attacking team that hardly reaches the box: entered, tried
        self.news = None        # when a sign first became clear, team, sign, reason
        self.queue = []         # signals not yet written down: kind, defending team, value
        self.fired = []         # signals of an attack for SignalWatch: time, kind, attacking team, value, depth, team-mates along, who had the ball
        self.count = 0          # how many shots were taken in
        self.after = float("-inf")
        self.clear()

    def clear(self):
        self.team = None        # the defending team of the attack going on
        self.rows = []          # time, metres from the goal line, room
        self.path = deque()             # time, defending team, depth of the ball
        self.ahead = deque(maxlen=4)    # time, defending team, whether it is being outrun
        self.open = deque(maxlen=3)     # time, defending team, defenders in front of the ball, who is near it, its depth

    def fire(self,now,kind,team,value,depth,ball,players,way):
        """Announce a signal of the attack on this defending team."""
        self.queue.append((kind,team,value))
        along = sum(i!=team and relative(x,way)<depth+6 and hypot(x-ball[0],y-ball[1])>2.5 for i,x,y in players)
        keeps = self.keeps(now)
        self.fired.append((now,kind,1-team,round(value),depth,along,"tidak terlihat" if keeps is None else "bek" if keeps==team else "penyerang"))

    def close(self,until=float("inf")):
        rooms = [room for t,_,room in self.rows if t<=until]
        if len(rooms)>=4:
            self.attacks.append((self.rows[0][0],self.team,float(median(rooms))))
        self.clear()

    def observe(self,now,ball,players,people,direction,shots=(),stop=False,owner=None,touch=None):
        """ball, players (team, x, y) and people (x, y) are in metres.

        people are all persons seen, also those of an unknown team: a marker
        easily gets no colour. shots is ShotTracker.done. touch is the team
        at the ball, less certain than owner.
        """
        self.follow_ball(now,owner,touch,stop)
        new,self.count = shots[self.count:],len(shots)
        if stop or not direction or new or (self.told and owner is not None and owner!=self.told[1]):
            self.told = None
        if new and self.rows:
            self.close(new[-1][0]+.1)       # the flight of the ball says nothing about marking
        if new:
            self.after = max(self.after,new[-1][0]+4)
        if not direction:
            self.clear()
            return
        if stop or self.rows and now-self.rows[-1][0]>2.5:
            self.close()
        if stop or ball is None or now<self.after:
            return
        team = 0 if relative(ball[0],direction)<52.5 else 1
        way = direction if team==0 else -direction
        depth = relative(ball[0],way)
        lane = abs(ball[1]-34)<=min(16,.85*depth) and hypot(depth,ball[1]-34)<=24
        if not lane:
            self.told = None
        # Before the count of people: on a break the camera shows only five to seven.
        if self.keeps(now)==team:
            self.ahead.clear()          # a back pass runs at the goal as well, but nobody attacks
            self.path.clear()
            self.open.clear()
        else:
            self.outrun(now,team,depth,ball,players,people,way)
            self.left_behind(now,team,depth,ball,players,people,way)
        if len(people)<8 or not NEAR<=depth<=FAR or abs(ball[1]-34)>26:
            return
        if self.team!=team:
            kept = self.open,self.path,self.ahead
            self.close()
            self.team = team
            self.open,self.path,self.ahead = kept
        mates = [(x,y) for i,x,y in players if i!=team]
        room = min((hypot(x-ball[0],y-ball[1]) for x,y in people
                    if all(hypot(x-u,y-v)>.8 for u,v in mates)),default=9.)
        self.rows.append((now,depth,room))
        last = [row for row in self.rows if now-row[0]<=.8]
        if (lane and owner in (None,1-team) and mates and len(last)>=4 and now-last[0][0]>=.5 and all(d<=25 and r>=ALONE for _,d,r in last)
                and min(hypot(x-ball[0],y-ball[1]) for x,y in mates)<=2):
            if now-self.last_space.get(team,float('-inf'))>6:
                self.fire(now,SPACE,team,min(r for *_,r in last),depth,ball,players,way)
            self.last_space[team] = now
            self.told = now,1-team,min(r for *_,r in last)

    def follow_ball(self,now,owner,touch,stop):
        """Who has the ball. Once the defenders have it, the danger of a moment ago is over."""
        if stop:
            self.touch = self.has = None
            return
        sure = owner in (0,1)
        team = owner if sure else touch
        if team is None:
            return
        if sure or self.touch and self.touch[1]==team and now-self.touch[0]<=AGAIN:
            self.has = now,team
            self.race,self.through,self.told = (row if row and row[1]==team else None for row in (self.race,self.through,self.told))
        self.touch = now,team

    def keeps(self,now):
        """The team that has the ball or was the last to play it, or None."""
        return self.has[1] if self.has and 0<=now-self.has[0]<=KEEPS else None

    def outrun(self,now,team,depth,ball,players,people,way):
        """The ball runs at the goal with at most one defender in front of it: a high line or a lost race.

        This comes earlier than left_behind, when the keeper is often not in the picture yet.
        """
        while self.path and (now-self.path[0][0]>1.2 or self.path[0][1]!=team):
            self.path.popleft()
        self.path.append((now,team,depth))
        start = next((row for row in self.path if now-row[0]>=.6),None)
        # The runner is often metres behind a ball he pushed ahead, so only a defender at the ball matters.
        rival = min((hypot(x-ball[0],y-ball[1]) for i,x,y in players if i==team),default=99.)
        front = [x for x,y in people if relative(x,way)<depth-1 and not (relative(x,way)<=6 and abs(y-34)<=8)]
        fast = (start is not None and RACE[0]<=depth<=RACE[1] and abs(ball[1]-34)<=ASIDE and len(people)>=5
                and start[2]-depth>RACING*(now-start[0]) and len(front)<=LEFT and rival>HELD)
        self.ahead.append((now,team,fast,len(front)))
        good = [row for row in self.ahead if row[2] and row[1]==team and now-row[0]<=1.5]
        if fast and len(good)>=3:
            if self.race is None or now-self.race[0]>6 or self.race[1]!=1-team:
                self.fire(now,OUTRUN,team,len(front),depth,ball,players,way)
            self.race = now,1-team,len(front)

    def left_behind(self,now,team,depth,ball,players,people,way):
        """The attacker on the ball has the keeper and at most one defender in front of him.

        The keeper has to be in the picture, or the defenders may be outside it.
        """
        mates = [(x,y) for i,x,y in players if i!=team]
        behind = sum(i==team and relative(x,way)>=depth-1 for i,x,y in players)
        front = sorted((relative(x,way),abs(y-34)) for x,y in people
                       if relative(x,way)<depth-1 and all(hypot(x-u,y-v)>.8 for u,v in mates))
        if (not THROUGH[0]<=depth<=THROUGH[1] or abs(ball[1]-34)>WIDE or behind<2 or not mates
                or not front or front[0][0]>=9 or front[0][1]>=10 or len(front)-1>LEFT):
            self.open.clear()
            return
        near = min(hypot(x-ball[0],y-ball[1]) for x,y in mates)
        rival = min(hypot(x-ball[0],y-ball[1]) for i,x,y in players if i==team)
        self.open.append((now,team,len(front)-1,near,near<=min(CHASE,rival),depth))
        # MEX scored against BRA with the ball three to five metres ahead of the runner for a second.
        if (len(self.open)<3 or now-self.open[0][0]>1.2 or any(row[1]!=team for row in self.open)
                or min(row[3] for row in self.open)>2 and not
                (all(row[4] for row in self.open) and self.open[0][5]-self.open[-1][5]>=1)):
            return
        count = max(row[2] for row in self.open)
        if not any(i==team and now-t<6 for t,i in self.beaten[-3:]):
            self.beaten.append((now,team))
            self.fire(now,BEHIND,team,count,depth,ball,players,way)
        self.through = now,1-team,count

    def conceded(self,now,key):
        """The board shows a goal against this team."""
        self.goals.append((now,"ab".index(key)))

    @staticmethod
    def spacious(rooms):
        """Whether the attackers get clearly more room than normal, attack by attack."""
        found,loose = False,0
        for n,room in enumerate(rooms,1):
            loose += room>=ROOM
            found = n>=ATTACKS and loose>=(STILL if found else LOOSE)*n
        return found

    def judge(self,patterns,now):
        """Per team the signs, or None while nothing can be judged, and the reasons."""
        totals = {**patterns.attacks.stats(now),**patterns.reach_stats(now),**patterns.shots.stats(now),**patterns.mistakes.stats(now),
                  **patterns.board_stats()}
        keepers = patterns.keeper_report(now)
        found = []
        shown = self.history[-1][1:] if self.history else ((),())
        before = ["RAPUH" if DEFENCE in (signs or ()) else "" for signs in shown]
        # Goals that were seen and defenders left behind have signs of their own.
        for i,(word,why) in enumerate(defence_grades(totals,before)):
            signs,reasons,known = [],[],bool(word)
            rooms = [room for t,team,room in self.attacks if team==i and t<=now]
            loose = sum(room>=ROOM for room in rooms)
            if len(rooms)>=ATTACKS:
                known = True
                if self.spacious(rooms):
                    signs.append(SPACE)
                    reasons.append(f"{loose} dari {len(rooms)} serangan lawan diberi ruang {ROOM:.0f} meter atau lebih")
            if keepers[i][0]:
                known = True
                if keepers[i][0]=="JELEK":
                    signs.append(KEEPER)
                    reasons.append(keepers[i][1])
            if word=="RAPUH":
                signs.append(DEFENCE)
                reasons.append(", ".join(why))
            passed = sum(team==i and t<=now for t,team in self.beaten)
            if passed>=TIMES:
                known = True
                signs.append(BEHIND)
                reasons.append(f"{passed} kali lawan lolos dari bek")
            found.append((signs if known else None,reasons))
        return found

    def blocked(self,patterns,now):
        """The attacking teams that hardly ever reach the box, with their figures.

        That is none of four, or one of five. Later attacks of such teams came
        through about as often as those of others, so this is no forecast.
        """
        reached,shots = patterns.reached(now),patterns.shots.stats(now)
        found = {}
        for i,key in enumerate("ab"):
            entered,tried = reached[key]
            limit = (FREED if i in self.stuck else STUCK)*tried
            if tried>=TRIED and entered<=limit and shots[f"tembakan_{key}_laga"]<=limit:
                found[i] = entered,tried
        return found

    def remember(self,patterns,now):
        """Once a second, so a goal can be compared with what was shown before it."""
        if self.history and 0<=now-self.history[-1][0]<1:
            return
        found = self.judge(patterns,now)
        for i,(signs,reasons) in enumerate(found):
            for sign,reason in zip(signs or (),reasons):
                if (i,sign) not in self.known and (self.news is None or now-self.news[0]>=SHOWN):
                    self.known.add((i,sign))
                    self.news = now,i,sign,reason
                    self.queue.append((sign+"!",i,reason))
        self.stuck = self.blocked(patterns,now)
        for i,(entered,tried) in self.stuck.items():
            if (i,BLOCKED) not in self.known and (self.news is None or now-self.news[0]>=SHOWN):
                self.known.add((i,BLOCKED))
                # Like the other signals it names the defending team.
                self.news = now,1-i,BLOCKED,f"{entered} dari {tried} serangan masuk kotak"
                self.queue.append((BLOCKED+"!",*self.news[1::2]))
        self.history.append((now,*(signs for signs,_ in found)))
        while now-self.history[0][0]>240:
            self.history.popleft()

    def shown(self,now):
        """The signs of a and b as they were known at that time."""
        i = bisect_right(self.history,now,key=lambda row:row[0])-1
        return self.history[i][1:] if i>=0 and now-self.history[i][0]<=20 else (None,None)

    def stats(self,end):
        result = {}
        for i,(key,signs) in enumerate(zip("ab",self.shown(end))):
            rooms = [room for t,team,room in self.attacks if team==i and t<=end]
            result.update({f"titik_lemah_{key}":words(signs),
                           f"serangan_diukur_ruang_{key}":len(rooms),
                           f"serangan_diberi_ruang_{key}":sum(room>=ROOM for room in rooms),
                           f"bek_ketinggalan_{key}":sum(team==i and t<=end for t,team in self.beaten),
                           f"kebobolan_{key}":sum(team==i and t<=end for t,team in self.goals)})
        return result


def signal_text(kind,team,value,names):
    """A signal in words. team is the defending one."""
    weak,strong = names[team],names[1-team]
    if kind==BEHIND:
        return f"BEK {weak} KETINGGALAN!  {strong} lolos, tinggal "+(f"{value} bek dan kiper" if value else "kiper")
    if kind==OUTRUN:
        return f"BEK {weak} KALAH LARI!  {strong} lari ke gawang, "+(f"tinggal {value} orang di depannya" if value else "tidak ada yang menghadang")
    if kind==SPACE:
        return f"RUANG KOSONG!  {strong} bebas {value:.0f} meter di depan gawang {weak}"
    if kind==KICK:
        return f"TENDANGAN BEBAS!  {strong} {value:.0f} meter dari gawang {weak}"
    if kind.rstrip("!")==BLOCKED:
        return f"SERANGAN {strong} BUNTU:  {value}"
    title = {KEEPER:f"KIPER {weak} LEMAH",DEFENCE:f"BEK {weak} LEMAH",SPACE:f"{weak} BANYAK RUANG KOSONG",
             BEHIND:f"BEK {weak} SERING KETINGGALAN"}[kind.rstrip("!")]
    return f"{title}:  {value}"


def goal_near(weak,now):
    """The danger of this moment: its kind, the attacking team and the value, or None. The most urgent one comes first."""
    return next(((kind,*row[1:3]) for kind,row in ((KICK,weak.kick),(BEHIND,weak.through),(OUTRUN,weak.race),(SPACE,weak.told))
                 if row and 0<=now-row[0]<=2.5),None)


def live_signal(weak,names,now,playing):
    """The signal to show now, or nothing."""
    near = goal_near(weak,now) if playing else None
    if near:
        kind,team,value = near
        return signal_text(kind,1-team,value,names)
    if weak.news and 0<=now-weak.news[0]<=SHOWN:
        _,team,sign,reason = weak.news
        return signal_text(sign+"!",team,reason,names)
    return ""


def words(signs):
    return "" if signs is None else " + ".join(signs) or "tidak ada"


def weak_text(names,found):
    """One short line, the weakest team first, and how much attention it deserves."""
    if all(signs is None for signs in found):
        return "TITIK LEMAH:  belum cukup terbaca",""
    rows = sorted(zip(names,found),key=lambda row:-len(row[1] or ()))
    text = "  ·  ".join(f"{name} "+(", ".join(signs) if signs else "belum terbaca" if signs is None else "belum ada")
                        for name,signs in rows)
    return "TITIK LEMAH:  "+text,("RENDAH","SEDANG","TINGGI")[min(2,len(rows[0][1] or ()))]


def stuck_text(weak,names):
    """Added to the line on the screen for as long as it is true."""
    return "".join(f"  ·  serangan {names[i]} buntu ({entered} dari {tried})"
                   for i,(entered,tried) in sorted(weak.stuck.items()))


def weak_detail(name,found):
    signs,reasons = found
    return (f"Titik lemah {name}: "+("belum cukup data" if signs is None else ", ".join(signs) or "belum ada")
            +("  ·  "+"; ".join(reasons) if signs else ""))
