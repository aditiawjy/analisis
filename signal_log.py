"""Write every signal down with whether that team then scored, to find out what the signals are worth."""
import time

BEFORE,LATE = 12.,3.    # a goal belongs to signals from this long before it; its moment is an estimate, so also just after
WAIT = 150.             # the board changes after the celebration and replays, at most this much later
FIELDS = ["waktu","laga","menit","skor","sinyal","tim","warna","orang_di_depan","jarak_gawang","teman_ikut",
          "jadi_gol","detik_ke_gol","skor_gol"]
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
        for t,kind,team,value,depth,mates in fired:
            if not teams:
                continue
            side = None if not order else team if order==1 else 1-team
            row = dict.fromkeys(FIELDS,"")
            row.update(waktu=time.strftime("%H:%M:%S",time.localtime(time.time()-(now-t))),laga=match,menit=board.shown_clock(),
                       skor="-".join(map(str,board.score)) if board.score else "",sinyal=kind,
                       tim="" if side is None else names[side] or "",warna=teams[team],
                       orang_di_depan=value,jarak_gawang=round(depth),teman_ikut=mates)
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
