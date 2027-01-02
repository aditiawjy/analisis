"""Keep the counts of a match when the program is closed and opened again.

What was seen is saved every few seconds. After a restart it is taken over only
when the scoreboard proves that it is still the same match: the same two teams,
no fewer goals, and a clock that fits the time in between. Until that is known
the old file is left alone. A different match starts from zero.

The same is done when the user has the teams recognised again. Then the counts
only return for the same two colours, as others may have been counted wrongly.
When the program itself noticed that one colour was wrong, the other one still
tells which team is which, and nothing is lost.
"""
import json
import os
import time

from defense_tracker import Attack
from scoreboard_reader import mended


VERSION = 1
NEEDED = {"now","wall","since","names","score","clock","clock_at","rate","teams","order","data"}
FILE = "laga_terakhir.json"
SPARE = "laga_terakhir_cadangan.json"   # an older one, surely on the disk when the power fails
KEEP = 60.          # seconds between two spares
SAVE = 5.           # seconds between two saves
OLDEST = 30*60      # a longer pause outlasts any match
BREAK = 7*60        # the clock may stand still this long: half-time, drinks, replays
TOLD = 5            # pictures of a player's name that are enough to tell his team again
SURE = 20           # seconds the board must contradict before the old counts are dropped
EDGES = (2700,5400,6300)    # each half restarts its clock here


def snapshot(patterns):
    """Everything counted for the whole match. Times stay on the running clock."""
    p = patterns
    return dict(
        entries=[[t,k,*p.entries.origins.get(t,((),None))] for t,k in p.entries.events],
        observed=p.entries.observed,
        shots=p.shots.done,inferred=p.shots.inferred,dangers=p.shots.dangers,
        results=[[t,k,kind] for (t,k),kind in p.results.results.items()],
        attacks=[[t,k,kind,a.side,a.began,a.start,a.entered,a.ended,a.result,a.best,a.ahead,a.across]
                 for t,k,kind,a in p.attacks.done],
        losses=p.mistakes.losses,free=p.mistakes.free,headers=p.headers.done,
        spaces=p.weak.attacks,conceded=p.weak.goals,beaten=p.weak.beaten,
        stories=[[t,k,story] for (t,k),story in p.story.done.items()],goal_stories=p.story.goals,
        corners=p.corners.done,cuts=p.cuts.done,lost=p.cuts.lost,duels=p.duels.done,dribbled=p.duels.lost,missed=p.missed.done,free_kicks=p.free.done,support=p.support.done,form=p.form.dump(),seen_from=p.seen_from)


def restore(patterns,data,shift,swapped=False):
    """Put the saved events before those seen since the restart.

    shift turns saved times into times of the clock running now. swapped: the
    teams were recognised in the other order.
    """
    p = patterns
    at = lambda t:None if t is None else t+shift
    key = lambda k:{"a":"b","b":"a"}[k] if swapped else k
    team = lambda i:1-i if swapped and i is not None else i
    p.entries.events[:0] = [(at(t),key(k)) for t,k,_,_ in data["entries"]]
    for t,_,before,after in data["entries"]:
        p.entries.origins.setdefault(at(t),[tuple((at(u),team(i)) for u,i in before),team(after)])
    for k,t in data["observed"].items():
        if p.entries.observed[key(k)] is None:
            p.entries.observed[key(k)] = at(t)
    done = [(at(t),key(k),d) for t,k,d in data["shots"]]
    p.shots.done[:0] = done
    # Those have a result already; the next new shot is still to be watched.
    p.results.count += len(done)
    p.weak.count += len(done)
    p.shots.inferred[:0] = [(at(t),key(k)) for t,k in data["inferred"]]
    p.shots.dangers[:0] = [(at(t),key(k),d) for t,k,d in data["dangers"]]
    p.results.results.update({(at(t),key(k)):kind for t,k,kind in data["results"]})
    attacks = []
    for t,k,kind,side,began,start,entered,ended,result,best,ahead,*across in data["attacks"]:
        attack = Attack(side,at(began),at(start),())
        attack.entered,attack.ended,attack.result,attack.best = at(entered),at(ended),result,best
        attack.ahead = [(at(u),n) for u,n in ahead]
        attack.wide = [y for y in across if y is not None]     # not in older files
        attacks.append((at(t),key(k),kind,attack))
    p.attacks.done[:0] = attacks
    p.mistakes.losses[:0] = [(at(t),team(i)) for t,i in data["losses"]]
    p.mistakes.free[:0] = [(at(t),team(i)) for t,i in data["free"]]
    p.headers.done[:0] = [(at(t),team(i)) for t,i in data["headers"]]
    # A file from an older version does not have these.
    p.weak.attacks[:0] = [(at(t),team(i),room) for t,i,room in data.get("spaces",())]
    p.weak.goals[:0] = [(at(t),team(i)) for t,i in data.get("conceded",())]
    p.weak.beaten[:0] = [(at(t),team(i)) for t,i in data.get("beaten",())]
    p.story.done = {**{(at(t),key(k)):story for t,k,story in data.get("stories",())},**p.story.done}
    p.story.goals[:0] = [(at(t),key(k),story) for t,k,story in data.get("goal_stories",())]
    p.corners.done[:0] = [(at(t),key(k)) for t,k in data.get("corners",())]
    p.cuts.done[:0] = [(at(t),team(i)) for t,i in data.get("cuts",())]
    p.cuts.lost[:0] = [(at(t),team(i)) for t,i in data.get("lost",())]
    p.duels.done[:0] = [(at(t),team(i),how) for t,i,how in data.get("duels",())]
    p.duels.lost[:0] = [(at(t),team(i)) for t,i in data.get("dribbled",())]
    p.free.done[:0] = [(at(t),key(k),far,across) for t,k,far,across in data.get("free_kicks",())]
    p.missed.done[:0] = [(at(t),team(i)) for t,i in data.get("missed",())]
    p.support.done[:0] = [(at(t),team(i),n) for t,i,n in data.get("support",())]
    p.form.count += len(done)
    for seen in p.unnamed:
        seen[0] += len(done)
    known = [m for m in (p.seen_from,data.get("seen_from")) if m is not None]
    p.seen_from = min(known,default=None)
    if "form" in data:
        p.form.load(data["form"],at,key)


def same_match(old,names,score,seconds,seen):
    """Whether the board now shows the saved match. seen is when, in wall time."""
    if not all(a==b or mended(a,b) or mended(b,a) for a,b in zip(old["names"],names)):
        return False
    if any(now<before for now,before in zip(score,old["score"])):
        return False
    elapsed = seen-old["clock_at"]
    if not 0<=elapsed<=OLDEST:
        return False
    last = old["clock"]
    restart = any(edge<=seconds<=edge+180 and last>=edge for edge in EDGES)
    if seconds<last-60 and not restart or seconds>last+elapsed*20+180:
        return False
    # A later match of the same teams would show too early a minute by now.
    return restart or seconds-last>=max(.8,.4*(old["rate"] or 0))*(elapsed-BREAK)


def players_swapped(old,form):
    """Whether team a was team b before, as at least three players tell who were seen before and since; None otherwise."""
    if not old or not old.get("players"):
        return None
    lead = old["votes"][0][0]-old["votes"][0][1]-old["votes"][1][0]+old["votes"][1][1]
    if not lead:
        return None
    before = {}
    for p in old["players"]:
        if sum(p["names"].values())>=TOLD:
            before.setdefault(tuple(p["name"]),set()).add(int((lead<0)!=(p["squad"]==1)))
    pairs = [before[p["name"]]!={form.team(p["squad"])} for p in form.players
             if len(before.get(p["name"],()))==1 and form.team(p["squad"]) is not None and sum(p["names"].values())>=TOLD]
    # The colours are only sure once the direction of play is.
    if len(pairs)<3 or len(set(pairs))>1 or form.direction() is None:
        return None
    return pairs[0]


class MatchMemory:
    """Saves the current match, and takes over the saved one once after a start."""
    def __init__(self,folder,wall=time.time):
        self.path = folder/FILE if folder else None
        self.spare = folder/SPARE if folder else None
        self.kept_at = float("-inf")
        self.sound = False      # the file can be read, so it may become the spare
        self.wall = wall
        self.old = self.read()
        self.asked = None       # when the teams were to be recognised again
        self.itself = False     # the program did that by itself, as one of the colours was wrong
        self.against = None     # since when the board has shown another match
        self.saved_at = float("-inf")
        self.started = None,0.  # the counters being saved, and since when they run

    def read(self):
        """The last file, or the spare when that one was cut short, as after a power failure."""
        for path in (self.path,self.spare) if self.path else ():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["version"]==VERSION and NEEDED<=set(data):
                    self.sound = path==self.path
                    return data
            except (OSError,ValueError,KeyError,TypeError):
                pass
        self.sound = False
        return None

    def forget(self):
        """The user reset the counts on purpose."""
        self.old = self.against = self.asked = None
        self.saved_at = float("-inf")
        if self.path:
            self.sound = False
            try:
                self.path.unlink(missing_ok=True)
                self.spare.unlink(missing_ok=True)
            except OSError as error:
                print(f"Catatan laga terakhir gagal dihapus: {error}",flush=True)

    def recall(self,patterns,board,now,itself=False):
        """The teams are about to be recognised again; the match may be the same."""
        if not self.path:
            return
        if self.old and self.asked is None:
            return          # still waiting for the board since the start
        if not self.old:
            self.save(patterns,board,now)
            # What the file holds may be older than these counters.
            if self.started[0] is not patterns.shots:
                return
            self.old = self.read()
        self.asked,self.against,self.itself = now,None,itself

    def renamed(self,teams):
        """Old and new name of a team whose colour was wrong while the other one stayed, or None."""
        before = tuple(self.old["teams"])
        if self.asked is None or not self.itself or len(set(before)&set(teams))!=1:
            return None
        return next(c for c in before if c not in teams),next(c for c in teams if c not in before)

    def poll(self,patterns,board,now):
        """Call often. Returns a line for the user when a match was taken over."""
        if not self.path:
            return ""
        if self.old:
            text = self.take_over(patterns,board,now)
            if self.old:
                return ""
            self.save(patterns,board,now)
            return text
        if now-self.saved_at>=SAVE:
            self.save(patterns,board,now)
        return ""

    @staticmethod
    def readable(patterns,board):
        return (len(patterns.tracker.teams)==2 and all(board.names) and board.score is not None
                and board.clock_seen is not None)

    def take_over(self,patterns,board,now):
        if not self.readable(patterns,board):
            return ""
        if self.asked is not None and (board.names_seen is None or board.names_seen<=self.asked):
            return ""       # these names are from before; another match may be on now
        old = self.old
        if not same_match(old,board.names,board.score,board._clock_seconds,self.wall()-(now-board.clock_seen)):
            # One misread digit must not throw the counts away.
            self.against = now if self.against is None else self.against
            if now-self.against>=SURE:
                self.old = self.asked = None
            return ""
        self.against = None
        renamed = self.renamed(patterns.tracker.teams)
        if self.asked is not None and not renamed and set(old["teams"])!=set(patterns.tracker.teams):
            self.old = self.asked = None
            return ""
        swapped = self.swapped(patterns,board)
        if swapped is None:
            return ""
        shift = (now-self.wall())+(old["wall"]-old["now"])
        try:
            restore(patterns,old["data"],shift,swapped)
            if getattr(board,"official",None) and not (self.asked is not None and self.itself):     # the board kept those
                board.official.load(old.get("official",{}),lambda t:t+shift)
            # CRO - ENG, 31 December 2026: opened again at 45:20, and with nothing known until 52:00 a goal went to the wrong team.
            for *pair,n in old.get("sides",()):
                if renamed:
                    pair = [renamed[1] if c==renamed[0] else c for c in pair]
                elif self.asked is not None and self.itself:
                    break           # the board kept those as well
                if set(pair)==set(patterns.tracker.teams):
                    board._add_side(tuple(pair),n)
        except (KeyError,TypeError,ValueError) as error:
            print(f"Catatan laga terakhir tidak bisa dipakai: {error}",flush=True)
            self.old = None
            return ""
        self.old = self.asked = None
        since = time.strftime("%H:%M",time.localtime(old["since"]))
        patterns.resumed = old["since"],now
        names = " - ".join(board.names)
        return (f"Laga {names} dilanjutkan. Hitungan sejak {since} ikut dipakai: "
                f"{len(old['data']['entries'])} bola masuk kotak, {len(old['data']['shots'])} tembakan.")

    def swapped(self,patterns,board):
        """Whether team a was team b before, or None while nobody can tell."""
        before,teams = tuple(self.old["teams"]),tuple(patterns.tracker.teams)
        if set(before)==set(teams):
            return before!=teams
        if renamed := self.renamed(teams):
            # ASM - LIV, 31 December 2026, 57:00: ASM in red and white was white first and red later, and all was lost.
            return before.index(renamed[0])!=teams.index(renamed[1])
        # JUV - ATA, 31 December 2026: other colours, and the match was over before the board told whose they are.
        told = players_swapped(self.old["data"].get("form"),patterns.form)
        if told is not None:
            return told
        order = board.team_order(patterns)
        return None if not order or not self.old["order"] else order!=self.old["order"]

    def save(self,patterns,board,now):
        if not self.path or self.old or not self.readable(patterns,board):
            return
        self.saved_at = now
        wall,rates = self.wall(),sorted(board.rates)
        if self.started[0] is not patterns.shots:       # new counters: another match, or a reset
            self.started = patterns.shots,wall-(now-patterns.samples[0][0] if patterns.samples else 0)
        since = patterns.resumed[0] if patterns.resumed else self.started[1]
        state = dict(version=VERSION,now=now,wall=wall,since=since,names=board.names,score=board.score,
                     clock=board._clock_seconds,clock_at=wall-(now-board.clock_seen),
                     rate=rates[len(rates)//2] if rates else None,teams=patterns.tracker.teams,
                     order=board.team_order(patterns),sides=[[*pair,n] for pair,n in getattr(board,"sides",{}).items()],data=snapshot(patterns),
                     official=board.official.dump() if getattr(board,"official",None) else {})
        temporary = self.path.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(state,default=float),encoding="utf-8")
            if self.sound and now-self.kept_at>=KEEP:
                os.replace(self.path,self.spare)
                self.kept_at = now
            os.replace(temporary,self.path)
            self.sound = True
        except OSError as error:
            print(f"Catatan laga gagal disimpan: {error}",flush=True)
