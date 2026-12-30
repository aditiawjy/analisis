"""An unproven sign of how close each team is to scoring, and a record of goals.

The points are a plain judgement, not learned from goals. Every goal is stored
with the sign as it was shown earlier, so cek_peluang.py can test the sign.
"""
from bisect import bisect_right
from collections import deque

from goal_pattern import story_columns
from weak_spots import live_signal, stuck_text, weak_text, words


SPAN = 90.        # an event loses its weight evenly over this time
MEDIUM,HIGH = 1.2,2.5
ENOUGH = 30       # seconds of visible play needed in the last SPAN
LEADS = (0,15,30,60)


def level(points):
    if points is None:
        return ""
    return "TINGGI" if points>=HIGH else "SEDANG" if points>=MEDIUM else "RENDAH"


class ChanceTracker:
    def __init__(self):
        self.history = deque()      # time, points a, points b; as shown then
        self.live = deque()         # seconds with visible play
        self.breaks = deque()       # start and end of recent pauses
        self.since = float("-inf")

    def restart(self,now):
        """After a goal the pressure starts from nothing again."""
        self.since = now
        self.history.append((now,0.,0.) if self.shown(now)[0] is not None else (now,None,None))

    def observe(self,patterns,now,playing):
        """Once a second is enough; playing means both teams can be seen."""
        if getattr(patterns.tracker,"offline",False):
            # Mark the gap immediately, including CSV/goal history. Do not
            # treat fallback colour tracks as seconds of observed ball play.
            if not self.history or self.history[-1][1] is not None or now-self.history[-1][0]>=1:
                self.history.append((now,None,None))
            while self.history and now-self.history[0][0]>240:
                self.history.popleft()
            return
        if playing:
            if self.breaks and self.breaks[-1][1] is None:
                self.breaks[-1][1] = now
        elif patterns.paused and (not self.breaks or self.breaks[-1][1] is not None):
            self.breaks.append([now,None])
        if self.history and 0<=now-self.history[-1][0]<1:
            return
        if playing:
            self.live.append(now)
        while self.live and now-self.live[0]>SPAN:
            self.live.popleft()
        while self.breaks and self.breaks[0][1] is not None and now-self.breaks[0][1]>180:
            self.breaks.popleft()
        while self.history and now-self.history[0][0]>240:
            self.history.popleft()
        mode = patterns.tracker.orientation
        sure = patterns.tracker.teams and (mode.manual or (mode.confirmed and not mode.conflict))
        if not sure or len(self.live)<ENOUGH:
            self.history.append((now,None,None))
            return
        self.history.append((now,*(self.points(patterns,key,now) for key in "ab")))

    def points(self,patterns,key,now):
        start = max(self.since,now-SPAN)
        weight = lambda t:1-(now-t)/SPAN
        inside = lambda t:start<t<=now
        attacks = [(t,a) for t,k,kind,a in patterns.attacks.done
                   if k==key and kind=="serangan" and inside(t)]
        reached = [(t,1.+.5*(a.defenders is not None and a.defenders<=3))
                   for t,a in attacks if a.result=="masuk"]
        failed = [t for t,a in attacks if a.result=="gagal"]
        # The same entry is seen by two trackers; count it once.
        for t,k in patterns.entries.events:
            if (k==key and inside(t) and patterns.entries.origin(t,k,now)=="serangan"
                    and all(abs(t-other)>3 for other,_ in reached)):
                reached.append((t,1.))
        shots = [(t,1.5 if d<=16.5 else 1.) for t,k,d in patterns.shots.done if k==key and inside(t)]
        total = (sum(weight(t)*w for t,w in reached+shots)+.4*sum(map(weight,failed)))
        if len(reached)+len(failed)>=3:
            total += 1      # repeated pressure
        return round(total,2)

    def shown(self,now):
        """Points for a and b as they were known at that time."""
        i = bisect_right(self.history,now,key=lambda row:row[0])-1
        if i<0 or now-self.history[i][0]>20:
            return None,None
        return self.history[i][1:]

    def stats(self,end):
        points = self.shown(end)
        result = {f"peluang_{k}":level(p) for k,p in zip("ab",points)}
        result.update({f"nilai_peluang_{k}":"" if p is None else p for k,p in zip("ab",points)})
        return result

    @staticmethod
    def threats(patterns):
        """Every time a team was seen at the goal, with that team."""
        return ([(t,k) for t,k in patterns.entries.events]+[(t,k) for t,k,_ in patterns.shots.done]
                +[(a.entered,k) for _,k,_,a in patterns.attacks.done if a.entered is not None])

    def goal_time(self,patterns,seen,team=""):
        """The board changes late, usually after the celebration and replay.

        Go back to the attack that made the goal. Otherwise that attack itself
        would look like a sign that came before it.
        """
        near = [t for t,k in self.threats(patterns) if not team or k==team]
        moment = None
        for a,b in reversed(self.breaks):
            if a>seen or min(b or seen,seen)-a<3:
                continue
            if moment is None and team and b is not None and (later := [t for t in near if b<=t<=seen]):
                # This break belongs to an earlier chance: the team was back at the goal after it.
                return max(later)
            # Celebration and replays can last a minute, but must have ended
            # recently. They follow each other closely: an earlier break,
            # before open play or another attack, is not part of them.
            if a<seen-150 or (b is not None and b<seen-60 if moment is None else
                              moment-b>10 or any(b<=t<=moment for t in near)):
                break
            moment = a
        if moment is None:
            moment = seen
        return max((t for t in near if moment-30<=t<=moment),default=moment)

    @classmethod
    def last_attacker(cls,patterns,moment):
        """Who was at the goal just before, for when the board cannot tell."""
        return max((row for row in cls.threats(patterns) if moment-30<=row[0]<=moment+1),default=(None,""))[1]

    @classmethod
    def only_attacker(cls,patterns,moment):
        """The team at the goal just before, or nothing if both were."""
        teams = {k for t,k in cls.threats(patterns) if moment-30<=t<=moment+1}
        return teams.pop() if len(teams)==1 else ""

    def before_goal(self,patterns,seen,team=""):
        """Signs at the goal and 15, 30 and 60 seconds earlier."""
        moment = self.goal_time(patterns,seen,team)
        result = {"detik_sebelum_papan":round(seen-moment)}
        for lead in LEADS:
            for key,points in zip("ab",self.shown(moment-lead)):
                result[f"peluang_{key}_{lead}d"] = level(points)
                result[f"nilai_{key}_{lead}d"] = "" if points is None else points
        return result


def chance_text(patterns,names,now,reading=None):
    """One short line for the screen, and whether it deserves attention."""
    if getattr(patterns.tracker,"offline",False):
        return "TITIK LEMAH dijeda selama pemulihan YOLO",""
    mode,close = patterns.tracker.orientation,None
    sure = mode.manual or (mode.confirmed and not mode.conflict)
    if not patterns.paused:
        shots = patterns.shots
        if shots.told and 0<=now-shots.told[0]<=4:
            _,key,distance = shots.told
            return f"TEMBAKAN {names['ab'.index(key)]}!  dari sekitar {distance:.0f} meter","TINGGI"
        close = shots.danger(now,patterns.tracker.direction if sure else None)
        if close:
            # Shot inference keeps a threat across brief occlusions. A current
            # possession claim, however, must be supported by this frame.
            team = "ab".index(close[0])
            history = patterns.possession.history
            current = history[-1] if history else None
            if not (current and current.seen and current.owner==team
                    and current.time==patterns.last and 0<=now-current.time<=.25
                    and shots.threat[0]==current.time
                    and (reading is None or (reading.team==team and reading.level=="serang"))):
                close = None
    signal = live_signal(patterns.weak,names,now,sure and not patterns.paused)
    if signal and not (close and "!" not in signal):
        return "SINYAL   "+signal,"SINYAL"
    if not patterns.paused:
        if close:
            return f"BAHAYA:  {names['ab'.index(close[0])]} pegang bola di depan gawang, {close[1]:.0f} meter","TINGGI"
    # The points of ChanceTracker are still logged, but 37 goals did not confirm them.
    text,strength = weak_text(names,patterns.weak.shown(now))
    return text+stuck_text(patterns.weak,names),strength


class GoalWatch:
    """Notice each new goal once and say which team scored, when known."""
    def __init__(self,board):
        self.board = board
        self.score,self.stamp = board.score,board.last_goal_at

    def poll(self,patterns,now):
        board,before = self.board,self.score
        fresh = board.last_goal_at is not None and board.last_goal_at!=self.stamp
        self.score,self.stamp = board.score,board.last_goal_at
        if not fresh or before is None or board.score is None:
            return None
        gain = [new-old for new,old in zip(board.score,before)]
        if sorted(gain)!=[0,1]:
            return None
        side = gain.index(1)
        order = board.team_order(patterns)
        teams = patterns.tracker.teams
        team = "" if not order or not teams else "ab"[side if order==1 else 1-side]
        names = board.display_names()
        row = dict(menit=board.shown_clock(),skor="-".join(map(str,board.score)),
                   nama_1=names[0],nama_2=names[1],
                   pencetak=names[side] or (teams["ab".index(team)] if team else ""),tim=team,
                   warna_a=teams[0] if teams else "",warna_b=teams[1] if teams else "",
                   **patterns.chances.before_goal(patterns,now,team))
        moment = now-row["detik_sebelum_papan"]
        row.update({f"titik_lemah_{key}_15d":words(signs) for key,signs in zip("ab",patterns.weak.shown(moment-15))})
        alone = patterns.chances.only_attacker(patterns,moment)
        if alone and teams:
            board.observe_scorer(teams,side,alone)
        shooter = team or patterns.chances.last_attacker(patterns,moment)
        if shooter:
            patterns.weak.conceded(moment,"ba"["ab".index(shooter)])
            before = len(patterns.shots.inferred)
            patterns.shots.scored(moment,shooter)
            if len(patterns.shots.inferred)>before:
                patterns.form.unseen_goals[moment,shooter] = now
            patterns.results.scored(moment,shooter,patterns.shots.done,now)
        story = patterns.story.goal(moment,shooter,patterns.sure_direction(),patterns.shots.done,patterns.corners.done) if shooter else None
        rival = names[1-side] or (teams["ba".index(shooter)] if shooter and teams else "")
        row.update(story_columns(story,row["pencetak"],rival))
        patterns.chances.restart(now)
        return row


def goal_text(row):
    """What was known about the team that conceded, 15 seconds before the goal."""
    who = f" {row['pencetak']}" if row["pencetak"] else ""
    text = f"GOL{who}!  Skor {row['skor']}."
    if row["tim"]:
        rival = "ba"["ab".index(row["tim"])]
        name = row["nama_2" if row["pencetak"]==row["nama_1"] else "nama_1"] or row["warna_"+rival]
        text += f"  Titik lemah {name} sebelum gol: {row[f'titik_lemah_{rival}_15d'] or 'belum terbaca'}."
    if row.get("cara_gol"):
        text += f"  Pola: {row['cara_gol']}."
    return text
