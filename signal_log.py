"""Write every signal down with whether that team then scored, to find out what the signals are worth."""
import time

from big_chances import alone
from goal_pattern import FIELDS as STORY_FIELDS

BEFORE,LATE = 12.,3.    # a goal belongs to signals from this long before it; its moment is an estimate, so also just after
WAIT = 150.             # the board changes after the celebration and replays, at most this much later
FIELDS = ["waktu","laga","menit","skor","sinyal","tim","warna","orang_di_depan","jarak_gawang","teman_ikut",
          "jadi_gol","detik_ke_gol","skor_gol","pemegang_bola"]
SHOT_FIELDS = ["waktu","laga","menit","skor","tim","warna",*STORY_FIELDS,"satu_lawan_satu","hasil","jadi_gol","skor_gol"]
PASS_FIELDS = ["waktu","laga","menit","tim_hilang","warna","jarak_m","detik","interception","alasan"]
NEW = 20.               # seconds; an older shot comes from before a restart
YES,NO,UNKNOWN = "ya","tidak","tidak diketahui"


class SignalWatch:
    """The signals of this session. The outcome stays empty until it is known."""
    def __init__(self):
        self.rows = []
        self.open = []          # time, row, score then, goals counted since then
        self.match = None
        self.changed = False    # there is something to save
        self.failed = False     # the last attempt to save went wrong, and the user was told

    def settle(self,entry,outcome):
        self.open.remove(entry)
        entry[1]["jadi_gol"] = outcome
        self.changed = True

    def poll(self,patterns,board,goal,now,match):
        """goal is what GoalWatch.poll returned; match is the number of the match."""
        if self.match!=match:
            for entry in list(self.open):       # the board of that match is gone
                self.settle(entry,UNKNOWN)
            self.match = match
        teams,names = patterns.tracker.teams,board.display_names()
        order = board.team_order(patterns) if teams else None
        fired,patterns.weak.fired = patterns.weak.fired,[]
        for t,kind,team,value,depth,mates,holder in fired:
            if not teams:
                continue
            side = None if not order else team if order==1 else 1-team
            row = dict.fromkeys(FIELDS,"")
            row.update(waktu=time.strftime("%H:%M:%S",time.localtime(time.time()-(now-t))),laga=match,menit=board.shown_clock(),
                       skor="-".join(map(str,board.score)) if board.score else "",sinyal=kind,
                       tim="" if side is None else names[side] or "",warna=teams[team],
                       orang_di_depan=value,jarak_gawang=round(depth),teman_ikut=mates,pemegang_bola=holder)
            self.rows.append(row)
            self.open.append([t,row,board.score and tuple(board.score),0])
            self.changed = True
        if goal:
            moment = now-goal["detik_sebelum_papan"]
            scorer = goal["warna_"+goal["tim"]] if goal["tim"] else ""
            for entry in list(self.open):
                t,row,score,_ = entry
                entry[3] += 1
                if -LATE<=moment-t<=BEFORE and scorer in ("",row["warna"]):
                    if scorer:
                        row.update(detik_ke_gol=round(max(0.,moment-t)),skor_gol=goal["skor"])
                    # Without a score then, a miss could not have been noticed either.
                    self.settle(entry,YES if scorer and score else UNKNOWN)
        for entry in list(self.open):
            t,_,score,goals = entry
            if now-t>WAIT:
                # A goal the board never showed properly must not count as a miss.
                known = score and board.score and sum(board.score)-sum(score)==goals
                self.settle(entry,NO if known else UNKNOWN)
        return self.changed


class ShotWatch(SignalWatch):
    """Every shot with what the defenders did before it, so goals can be compared with the other shots."""
    def __init__(self):
        super().__init__()
        self.story = None
        self.seen = set()       # time and team of the shots written down
        self.last = None        # the newest goal of GoalStory

    def poll(self,patterns,board,goal,now,match):
        story = patterns.story
        if self.match!=match or self.story is not story:
            for entry in list(self.open):       # a goal could no longer be linked to it
                self.settle(entry,UNKNOWN)
            self.match,self.story,self.last = match,story,None
            self.seen = set()
        told = story.goals[-1] if goal and story.goals and story.goals[-1] is not self.last else None
        self.last = story.goals[-1] if story.goals else None
        scored = told[:2] if told and goal["tim"]==told[1] else None
        teams,names = patterns.tracker.teams,board.display_names()
        order = board.team_order(patterns) if teams else None
        for (t,key),found in list(story.done.items()):
            if (t,key) in self.seen or not found or not teams or now-t>NEW and (t,key)!=scored:
                continue
            self.seen.add((t,key))
            team = "ab".index(key)
            side = None if not order else team if order==1 else 1-team
            row = dict.fromkeys(SHOT_FIELDS,"")
            row.update(waktu=time.strftime("%H:%M:%S",time.localtime(time.time()-(now-t))),laga=match,menit=board.shown_clock(),
                       skor="-".join(map(str,board.score)) if board.score else "",
                       tim="" if side is None else names[side] or "",warna=teams[team])
            self.tell(row,found)
            self.rows.append(row)
            self.open.append([t,row,board.score and tuple(board.score),0,key])
            self.changed = True
        if goal:
            moment = now-goal["detik_sebelum_papan"]
            for entry in list(self.open):
                t,row,_,_,key = entry
                entry[3] += 1
                if (t,key)==scored:
                    self.tell(row,story.done.get(scored))       # it may have been told better at the goal
                    row["skor_gol"] = goal["skor"]
                    self.settle(entry,YES)
                elif not scored and -LATE<=moment-t<=BEFORE:
                    self.settle(entry,UNKNOWN)
        for t,row,_,_,key in self.open:
            kind = patterns.results.results.get((t,key),"")
            if row["hasil"]!=kind:              # often known only after the restart
                row["hasil"],self.changed = kind,True
        for entry in list(self.open):
            t,_,score,goals,_ = entry
            if now-t>WAIT:
                known = score and board.score and sum(board.score)-sum(score)==goals
                self.settle(entry,NO if known else UNKNOWN)
        return self.changed

    @staticmethod
    def tell(row,story):
        row.update({k:"" if story.get(k) is None else story[k] for k in STORY_FIELDS} if story else {})
        row["satu_lawan_satu"] = "ya" if alone(story) else "tidak"


class PassWatch(SignalWatch):
    """Every ball lost to the rival, and why it did or did not count as an interception, to check that rule."""
    def poll(self,patterns,board,now,match):
        cuts,teams = patterns.cuts,patterns.tracker.teams
        log,cuts.log = cuts.log,[]
        names = board.display_names()
        order = board.team_order(patterns) if teams else None
        for t,team,length,seconds,why in log:
            if not teams:
                continue
            side = None if not order else team if order==1 else 1-team
            cut = any(winner==1-team and abs(at-t)<=3 for at,winner in cuts.done)
            self.rows.append(dict(waktu=time.strftime("%H:%M:%S",time.localtime(time.time()-(now-t))),laga=match,menit=board.shown_clock(),
                                  tim_hilang="" if side is None else names[side] or "",warna=teams[team],
                                  jarak_m="" if length is None else round(length,1),detik=round(seconds,1),
                                  interception=YES if cut else NO,alasan="" if cut else why))
            self.changed = True
