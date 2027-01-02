from collections import deque
from math import hypot, isfinite
import time

import cv2
import numpy as np

from attack_grade import attack_grades, lane_stats, quality_columns
from ball_tracker import BallEntries
from defense_tracker import AttackTracker, DefenseTracker, attempts
from defense_grade import DefenceRecord, defence_grades
from keeper_grade import keeper_columns, keeper_grades
from goal_pattern import GoalStory
from exchange import ONLY, exchange as attack_exchange, saba_openness, saba_seen
from five_points import Midfield, five_points
from big_chances import big_chance_text
from free_kicks import NEAR as KICK_NEAR, FreeKicks, free_kick_text
from defense_windows import DefenseWindows
from weak_spots import KICK, WeakSpots
from player_tracker import PlayerTracker, MarkerTracker, PenaltyTracker
from possession_tracker import BallHolder, PossessionTracker, nearby_team, relative
from shot_tracker import ShotTracker
from shot_result import LastView, ShotResults, at_body, beside, find_keeper, keeper_down
from header_tracker import HeaderTracker, at_goal
from chance_tracker import ChanceTracker
from name_plates import NamePlates
from support import Support
from player_form import UNREAD, PlayerForm, backs_list, backs_text, deeds_list, deeds_text, marks_list, player_text, sharp_list, standouts, squads_text, lately_list, lately_text
from player_signals import signals
from corner_tracker import CornerTracker
from interceptions import Interceptions
from missed_cuts import MissedCuts
from dribbles import Dribbles
from duels import Duels


NAMING = 3.         # seconds that a name may take to be read
LONG_AGO = 40.      # seconds after which a shot that is found is only counted, no longer followed


def minute_summary(rows):
    """Four completed, chronological reports. Never mix visual and match tempo."""
    last = rows[-1]
    result = {key:last[key] for key in ("laga","detik","waktu","menit","skor","nama_1","nama_2","tim_a","tim_b")}
    active = [r for r in rows if r["pola"]!="JEDA"]
    result["jeda"] = len(rows)-len(active)
    for i,r in enumerate(rows,1):
        result[f"pola_{i}"] = r["pola"]
    valid = [r for r in active if r["indeks_tempo"]!=""]
    kind = "Permainan" if any(r["jenis_tempo"]=="Permainan" for r in valid) else "Visual"
    tempos = [r["indeks_tempo"] for r in valid if r["jenis_tempo"]==kind]
    result.update(tempo_rata="",jenis_tempo=kind if tempos else "",tren="",interval_tempo=len(tempos))
    tempo_text = "Tempo belum cukup"
    if len(tempos)>=2:
        avg = round(sum(tempos)/len(tempos),1)
        result["tempo_rata"] = avg
        tempo_text = f"Tempo{' visual' if kind=='Visual' else ''} {avg:.1f}"
        if all(r["jenis_tempo"]==kind and r["indeks_tempo"]!="" for r in rows):
            change = (sum(tempos[2:])-sum(tempos[:2]))/2
            result["tren"] = "Naik" if change>=5 else "Turun" if change<=-5 else "Stabil"
            tempo_text += " "+result["tren"]

    teams = (last["tim_a"],last["tim_b"])
    colors = (last["warna_a"],last["warna_b"])
    compatible = all((r["warna_a"],r["warna_b"])==colors and
                     (not r["pemetaan_tim"] or (r["tim_a"],r["tim_b"])==teams) for r in active)
    measured = [r for r in active if r["gelombang_a"]!="" and r["gelombang_b"]!=""] if compatible else []
    result.update(interval_gerak=len(measured),maju_a="",maju_b="",porsi_maju_a="",porsi_maju_b="")
    movement = "Gerak belum cukup"
    if len(measured)>=2:
        a,b = (sum(r["gelombang_"+k] for r in measured) for k in ("a","b"))
        result.update(maju_a=a,maju_b=b)
        movement = f"Maju {teams[0]} {a} / {teams[1]} {b}"
        if a+b:
            share = round(100*a/(a+b))
            result.update(porsi_maju_a=share,porsi_maju_b=100-share)
            movement += f" ({share}/{100-share}%)"
    attacks = [0,0]
    exchanges = 0
    for r in active:
        if r["keyakinan"]=="RENDAH":
            continue
        if r["pola"]=="SALING SERANG":
            exchanges += 1
        elif r["pola"] in ("SERANGAN TERLIHAT","SERANGAN DOMINAN","SERANGAN SATU ARAH","TEKANAN BERUNTUN","SERANGAN BALIK"):
            for i,k in enumerate(("tim_a","tim_b")):
                if r["menyerang"]==r[k]:
                    attacks[i] += 1
    if not active:
        conclusion = "Jeda"
    elif not compatible:
        conclusion = "Identitas tim berganti"
    elif max(attacks)>=2 and not min(attacks) and max(attacks)>exchanges:
        i = int(attacks[1]>attacks[0])
        conclusion = f"{teams[i]} lebih sering menyerang ({attacks[i]}/4 interval)"
    elif exchanges>=2 or min(attacks)>0:
        conclusion = "Kedua tim bergantian menyerang"
    else:
        conclusion = "Belum ada pola berkelanjutan"
    result.update(kesimpulan=conclusion,ringkas=f"60 d | {tempo_text} | {movement}\n{conclusion} | Jeda {result['jeda']}/4")
    return result


class BoardWatch:
    """Learn the scoreboard's place by itself: it stays put while the pitch moves.

    Broadcasts hide it during replays, which otherwise look like live play.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.mean = self.spread = self.mask = None
        self.count = 0
        self.learned = float("-inf")

    @staticmethod
    def region(rgb):
        h,w = rgb.shape[:2]
        crop = np.ascontiguousarray(rgb[:max(1,round(.17*h)),:max(1,round(.45*w)),:3])
        return cv2.cvtColor(cv2.resize(crop,(288,61),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY).astype(np.float32)

    def learn(self,gray,now):
        if now-self.learned<.5:
            return
        self.learned = now
        if self.mean is None:
            self.mean,self.spread = gray.copy(),np.full_like(gray,20)
        rate = max(.08,1/(self.count+1))
        self.spread += rate*(np.abs(gray-self.mean)-self.spread)
        self.mean += rate*(gray-self.mean)
        self.count += 1
        if self.count<12:
            return
        edge = cv2.morphologyEx(self.mean,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        still = (edge>45)&(self.spread<11)
        # A line across the whole view is the video's border, not a board.
        still[still.mean(axis=1)>.6] = False
        self.mask = still if still.sum()>=150 else None

    def match(self,gray):
        """Likeness to the learned board, or None before it is known."""
        if self.mask is None:
            return None
        a,b = gray[self.mask],self.mean[self.mask]
        a,b = a-a.mean(),b-b.mean()
        size = float(np.sqrt((a*a).sum()*(b*b).sum()))
        return float((a*b).sum())/size if size else 0.


ANALYSIS_INTERVAL = .1  # target 10 Hz, skip missed frames instead of queuing them


class SceneFilter:
    """Cheap screen cues, independent of team colours and possession."""
    def __init__(self):
        self.previous = self.still_since = None
        self.cuts = deque()
        self.hold_until = 0.
        self.in_cut = False
        self.reason = ""
        self.board = BoardWatch()
        self.replay = False
        self.broken = float("-inf")
        self.gone = self.back = None
        self.clock = None
        self.half_clock = self.menu_since = None

    def moved(self):
        """The picture was cut out elsewhere, so the board sits elsewhere too."""
        self.board.reset()
        self.gone,self.back,self.replay,self.clock = None,None,False,None

    def clock_seen(self,clock,at):
        """A match clock that keeps running proves that this is no replay."""
        if clock and clock[:-3].isdigit() and clock[-2:].isdigit():
            seconds = int(clock[:-3])*60+int(clock[-2:])
            if 43*60<=seconds<=48*60:
                self.half_clock = at
            elif seconds>48*60:
                self.half_clock = None
        if not self.replay or not clock or self.gone is None or at<self.gone+.5:
            self.clock = None
            return
        total = int(clock[:-3])*60+int(clock[-2:])
        before,self.clock = self.clock,(total,at)
        if before and at-before[1]<=12 and 0<total-before[0]<=20*(at-before[1])+15:
            self.moved()

    def without_board(self,rgb,now):
        """True while the view that followed a camera break has no scoreboard."""
        gray = self.board.region(rgb)
        likeness = self.board.match(gray)
        if likeness is None or likeness>=.5:
            clear = likeness is None or likeness>=.7
            self.back = (now if self.back is None else self.back) if clear else None
            # A crowd or a wipe can resemble the board for a single frame.
            if self.replay and (not clear or now-self.back<.3):
                return True
            self.gone,self.replay = None,False
            if clear:
                self.board.learn(gray,now)
            return False
        self.back = None
        self.gone = now if self.gone is None else self.gone
        if now-self.broken<=1.:
            self.replay = True
        # The board may have moved or changed for good. Learn it again.
        if now-max(self.gone,self.broken)>(40 if self.replay else 6) or now-self.gone>90:
            self.board.reset()
            self.gone,self.replay = None,False
        return self.replay

    def repeated(self,now):
        """Whether the picture of this moment is the one before it once more."""
        return self.still_since is not None and self.still_since<now

    def observe(self,rgb,now,score,peak):
        h,w = rgb.shape[:2]
        small = rgb[h//8:7*h//8:max(1,h//36),::max(1,w//64),:3].astype(np.int16)
        r,g,b = small.transpose(2,0,1)
        grass = ((g>r+10)&(g>b+10)&(g>38)).mean()
        still = (self.previous is not None and self.previous.shape==small.shape
                 and np.abs(small-self.previous).mean()<.45)
        self.previous = small
        if not still or self.still_since is None:
            self.still_since = now
        cut = score>65 or (score>30 and peak<.08)
        if cut and not self.in_cut:
            self.cuts.append(now)
        self.in_cut = cut
        while self.cuts and now-self.cuts[0]>5:
            self.cuts.popleft()
        if cut or grass<.39:
            self.hold_until = now+(.95 if len(self.cuts)>=2 else .35)
            self.broken = now
        # SABA interval screen: dark stats panel above the white menu strip.
        menu = False
        if grass<.15 and self.half_clock is not None and 0<=now-self.half_clock<150:
            strip = rgb[round(.82*h):round(.89*h):3,w//10:9*w//10:4,:3]
            panel = rgb[h//4:2*h//3:4,w//3:2*w//3:4,:3]
            menu = (strip.size and panel.size and (strip.min(axis=2)>155).mean()>.46
                    and (panel.max(axis=2)<110).mean()>.55)
        if not menu:
            self.menu_since = None
        elif self.menu_since is None:
            self.menu_since = now
        if menu and now-self.menu_since>=.6:
            self.reason = "Turun minum"
        elif now-self.still_since>=1.:
            self.reason = "Gambar diam"
        elif now<self.hold_until:
            self.reason = ("Dugaan replay" if len(self.cuts)>=2 else
                           "Di luar lapangan" if grass<.39 else "Transisi kamera")
        else:
            self.reason = "Dugaan replay" if self.without_board(rgb,now) else ""
        return self.reason


class MatchPatterns:
    """Rolling wall-clock windows. Missing observations never count as quiet play."""
    windows = (30, 60, 120, 10, 180)

    def __init__(self):
        self.remember = None    # called before the teams are recognised again
        self.trail = None       # jejak.Trail, when the places are to be kept for a replay
        self.reader = None      # Tesseract and the thread that runs it, for the players' names
        self.reset()

    def enable_body_tracking(self):
        self.tracker.start_body()

    def enable_names(self,executable,worker):
        """Read the players' names at the bottom of the video."""
        self.reader = (executable,worker) if executable else None
        self.plates.executable = executable

    def standouts(self):
        """Per team the players in form and those who struggle."""
        return standouts(self.form.marks(self.results.results))

    def squads_text(self,names):
        """The teams by the marks of their players, and who goes up or down of late."""
        everybody,names = self.form.roster(self.results.results),dict(zip("ab",names))
        return "\n".join(filter(None,(squads_text(everybody,names),lately_text(self.form.lately(self.results.results,everybody),names))))

    def signals(self,chances):
        """What speaks for and against every player now, by his index in the form."""
        everybody = self.form.roster(self.results.results)
        return signals(everybody,self.form.lately(self.results.results,everybody),chances)

    def deeds_text(self,names):
        names = dict(zip("ab",names))
        return "\n".join(filter(None,(deeds_text(self.form.actions(self.results.results),names),backs_text(self.form.backs(),names),
                                        big_chance_text(self,names),free_kick_text(self.free,self.story.goals,names))))

    def players_stats(self):
        did,everybody = self.form.actions(self.results.results),self.form.roster(self.results.results)
        backs,lately = self.form.backs(),self.form.lately(self.results.results,everybody)
        return {**{f"pemain_{kind}_15m_{key}":lately_list(lately,key,kind) for kind in ("naik","turun","salah") for key in "ab"},
                **self.form.most(self.results.results),**{f"pemain_nilai_{key}":marks_list(everybody,key) for key in "ab"},
                **{f"pemain_{word}_{key}":"; ".join(map(player_text,rows))
                   for key,found in self.standouts().items() for word,rows in zip(("bagus","kurang"),found)},
                **{f"pemain_{what}_{key}":deeds_list(did,key,what) for key in "ab" for what in ("tembakan","gol","dipotong","memotong","mematikan","gagal","dilewati","melewati")},
                **{f"bek_naik_{key}":backs_list(backs,key) for key in "ab"},
                **{f"bek_belum_naik_{key}":backs_list(backs,key,False) for key in "ab"},
                **{f"pemain_tajam_{key}":sharp_list(did,key) for key in "ab"}}

    def reset(self, teams=(), keep_tempo=False):
        self.board_order = None
        previous = getattr(self,"tracker",None)
        self.tracker = PlayerTracker()
        if previous:
            self.tracker.recovery = previous.recovery
            self.tracker.body = previous.body
            self.tracker.reset_body()
        self.tracker.teams = teams
        self.tracker.orientation.manual = bool(teams)
        self.samples = deque()
        self.performance = deque(maxlen=18)
        self.video_frames = deque(maxlen=30)
        self._live = {}
        if not keep_tempo:
            self.tempo = deque()
        self.quality = deque()
        self.scene = SceneFilter()
        self.paused = ""
        self.dead = False       # the match clock stands, so the ball is out of play
        self.defense = DefenseTracker()
        self.attacks = AttackTracker()
        self.shots = ShotTracker()
        self.results = ShotResults()
        self.plates = NamePlates(self.reader[0] if self.reader else None)
        self.form = PlayerForm()
        from saba_rating import BlockTracker
        self.saba_blocks = BlockTracker()
        self.saba_zone = None
        self.unnamed = deque()  # pictures whose names are still being read
        self.told = {}          # what the names said about each shot, as passed on
        self.corners = CornerTracker()
        self.cuts = Interceptions()
        self.duels = Duels()
        self.dribbles = Dribbles()
        self.midfield = Midfield()
        self.missed = MissedCuts()
        self.support = Support()
        self.last_view = LastView()
        self.mistakes = DefenceRecord()
        self.weak = WeakSpots()
        self.exposures = DefenseWindows()
        self.away = False           # the camera cut away, and no player was seen on the pitch since
        self.story = GoalStory()    # how the ball and both teams moved before each shot and goal
        self.free = self.story.free = FreeKicks()
        self.board = None       # goals of a and b on the scoreboard, and the minute
        self.verdicts = ("",""),("","")     # on the attack and the defence of a and b, until now
        self.saved = None       # by the game's own count: goals and saves of both keepers, order of the names,
                                # per keeper goals, saves and since when they stand, and the saves that are certain
        self.keepers = "",""    # the verdict on them until now
        self.headers = HeaderTracker()
        self.chances = ChanceTracker()
        self.boxes = PenaltyTracker()
        self.entries = BallEntries()
        self.possession = PossessionTracker()
        self.holder = BallHolder()
        self.direction_changed = False
        self.began = None       # first picture since these counters were empty
        self.seen_from = None   # lowest match minute read since then
        self.resumed = None     # counts taken over from before a restart: since when, and when
        self.last = None
        self.current = None

    def configure_sides(self, ours, opponent, goal,referee="Otomatis",assistants=True):
        if ours==opponent or goal not in ("Kiri","Kanan"):
            raise ValueError("Periksa tim dan sisi gawang.")
        self.reset((ours,opponent),keep_tempo=True)
        self.tracker.locked_at = time.monotonic()
        self.tracker.referee = referee
        self.tracker.assistants = assistants
        self.tracker.direction = 1 if goal=="Kiri" else -1
        self.possession.our_direction = self.tracker.direction
        print(f"Tim manual: {ours} / {opponent}, gawang kita {goal}, filter wasit: {referee or 'nonaktif'}",flush=True)

    def reset_stats(self):
        side = self.possession.our_direction
        direction,orientation = self.tracker.direction,self.tracker.orientation
        referee,assistants = self.tracker.referee,self.tracker.assistants
        order = self.board_order
        self.reset(self.tracker.teams)
        self.board_order = order
        self.tracker.referee,self.tracker.assistants = referee,assistants
        self.tracker.direction = direction
        self.tracker.orientation.manual = orientation.manual
        self.tracker.orientation.confirmed = orientation.confirmed
        self.tracker.orientation.settled = orientation.settled
        for name in ("half","resumed","checked","whole"):
            setattr(self.tracker.orientation,name,getattr(orientation,name))
        self.possession.our_direction = side

    def swap(self):
        self.exposures.clear()
        self._live.clear()
        self.tracker.direction *= -1
        self.tracker.orientation.manual = True
        self.direction_changed = True
        self.free.clear()
        self.midfield.clear()
        self.missed.clear()
        self.possession = PossessionTracker(self.tracker.direction if self.possession.our_direction else None)
        self.current = None
        self.results.pending = None     # its goal was the other one
        self.story.swapped()
        self.tracker.previous = None
        self.tracker.velocity.clear()
        self.tracker.reset_body()
        self.tracker.markers = MarkerTracker()
        self.tracker.visible = self.tracker.tracks = ()

    def observe(self, rgb, now, tempo=None, pause="", *, paced=False):
        if not paced and self.last is not None and now-self.last < ANALYSIS_INTERVAL-1e-8 and not (pause and not self.paused):
            return
        self._live.clear()
        started = time.perf_counter()
        again = not pause and self.scene.repeated(now)
        dt = min(.35, now-self.last) if self.last is not None and not again else 0
        self.last = now
        direction = self.tracker.direction
        if pause and not self.paused:
            # Never link a run, a pass, or a marker across a camera break.
            self.tracker.previous = None
            self.tracker.velocity.clear()
            self.tracker.visible = self.tracker.tracks = ()
            self.tracker.detected = 0
            self.tracker.markers = MarkerTracker()
            self.tracker.orientation.history.clear()
            self.tracker.reset_body(now)
        self.paused = pause
        m = None if pause else self.tracker.observe(rgb, now)
        if self.tracker.mismatch:
            gone,seen = self.tracker.mismatch
            print(f"Warna tim salah: {gone} tidak terlihat, {seen} sering terlihat. Mengenali ulang.",flush=True)
            if self.remember:
                self.remember(True)
            self.reset(keep_tempo=True)
            self.last,self.paused = now,pause
            return
        changed = self.direction_changed or self.tracker.direction != direction
        offline = self.tracker.offline
        self.direction_changed = False
        if changed:
            # Keep past measurements, but never join runs across a side change.
            dt = 0.
            sure = self.tracker.orientation.manual or self.tracker.orientation.confirmed
            if self.tracker.teams:
                way = "kanan" if self.tracker.direction==1 else "kiri"
                print(f"Arah serangan: {self.tracker.teams[0]} menyerang ke {way}{'' if sure else ' (perkiraan)'}.",flush=True)
        both = bool(self.tracker.teams and self.tracker.visible and all(self.tracker.visible))
        self.possession.observe(self.tracker,now,dt,changed)
        # Track the ball throughout discovery, but attribute no event to a
        # side until the two kits have passed validation.
        unknown = len(self.tracker.teams)!=2 or self.tracker.teams[0]==self.tracker.teams[1]
        self.defense.observe(self.tracker,self.possession.history[-1],now,pause or changed or unknown)
        touch = None if unknown else self.ball_touch()
        header = self.find_header(now,bool(pause or changed or offline or unknown))
        if touch is None and header:
            touch = header[1]
        sample = self.possession.history[-1]
        # Only confirmed control can bridge an occlusion in possession statistics.
        self.holder.observe(now,sample.owner if sample.owner>=0 else None,sample.absolute,
                            bool(pause or changed or offline) or sample.reason in
                            ("Diperebutkan","Lintasan terputus","Bola bebas"))
        self.entries.observe(self.tracker,now,pause or offline or unknown,changed,touch)
        entry = self.entries.locked_side if self.entries.latest==now else None
        self.attacks.observe(self.tracker,self.possession.history[-1],None if pause else touch,
                             entry,now,bool(pause or changed or offline or unknown))
        if again:
            # What stays in place only because the video stalls is no evidence.
            self.corners.observe(now,None,(),None,again=True)
            self.unnamed.append([len(self.shots.done),now,(None,None),None,None,None,False,False,None,True])
            self.tell_form(now)
        else:
            # Ball and teams stay the same when only the direction is corrected.
            self.follow_shots(touch,now,bool(pause or offline or unknown),
                              pause in ("Di luar lapangan","Dugaan replay","Transisi kamera"))
            self.head_shot(header)
            self.follow_results(now,bool(pause or changed or offline))
            self.follow_plates(rgb,touch,now,bool(pause),pause=="Gambar diam")
            self.follow_mistakes(touch,now,bool(pause or changed or offline))
            self.follow_story(now,bool(pause or offline))
        self.defense.follow_shots(self.shots.done,now)
        self.boxes.observe(self.tracker,self.possession.history[-1],now,pause or offline or unknown)
        self.chances.observe(self,now,both and not pause)
        self.weak.remember(self,now)
        self.quality.append((now,self.tracker.detected >= 4,both,changed,pause))
        while self.quality[0][0] < now-185:
            self.quality.popleft()
        self.current = m if m and m.valid else None
        # Never count a gap in tracking as continuous evidence of a group run.
        if self.samples and self.samples[-1][2] is None:
            dt = 0.
        self.samples.append((now,dt,self.current))
        self.tempo.append((now,None if pause else tempo))
        while self.tempo[0][0] < now-185:
            self.tempo.popleft()
        while self.samples[0][0] < now-185:
            self.samples.popleft()
        body = self.tracker.body
        self.video_frames.append((now,not again and not pause))
        self.performance.append((now,1000*(time.perf_counter()-started),body.tile_count if body else 0))

    def live_interval(self,now):
        """Screen capture target in seconds, using pitch coordinates in metres."""
        if not self.form.saba_active or self.paused or self.tracker.offline:
            self.saba_zone = None
            return ANALYSIS_INTERVAL
        if self.shots.done and 0 <= now-self.shots.done[-1][0] < 3:
            return 1/25
        sample = self.possession.history[-1] if self.possession.history else None
        ball = getattr(self.tracker.body,"ball",None)
        if sample and sample.seen and getattr(ball,"measured",False) and not getattr(ball,"discontinuity",False):
            x,y = sample.absolute,sample.lateral
            if x is not None and y is not None and 0 <= x <= 105 and 0 <= y <= 68:
                depth,offset = min(x,105-x),abs(y-34)
                if depth <= 16.5 and offset <= 20.16:
                    interval = 1/25
                elif depth <= 26.5 and offset <= 30.16:
                    interval = 1/15
                else:
                    interval = ANALYSIS_INTERVAL
                self.saba_zone = self.last,interval
        # Keep filming through a brief occlusion at the defender's feet.
        if self.saba_zone and 0 <= now-self.saba_zone[0] <= .5:
            return self.saba_zone[1]
        return ANALYSIS_INTERVAL

    def observe_blocked(self,now):
        """The video cannot be seen: report a pause, not a lack of play."""
        self.defense.clear_tracks()
        self.saba_blocks.frames.clear()
        self.saba_zone = None
        self.attacks.interrupt(now)
        self.shots.observe(now,None,None,None,True)
        self.results.observe(now,None,False,self.shots.done,None,True)
        self.tell_form(now,True)
        self.form.observe(now,(None,None),None,stop=True,frozen=True)
        self.corners.observe(now,None,(),None,frozen=True)
        self.cuts.observe(now,None,None,(),shots=self.shots.done,stop=True)
        self.duels.clear()
        self.dribbles.finish()
        self.free.clear()
        self.midfield.clear()
        self.missed.clear()
        self.mistakes.clear()
        self.weak.close()
        self.exposures.clear()
        self.story.observe(now,None,(),(),True)
        self.support.observe(now,None,(),None,True)
        self.headers.clear()
        self.holder.observe(now,None,stop=True)
        self.quality.append((now,False,False,False,"Video tidak terlihat"))
        while self.quality[0][0]<now-185:
            self.quality.popleft()

    def follow_shots(self,touch,now,stop,cut=False):
        self.began = now if self.began is None else self.began
        sample,mode,body = self.possession.history[-1],self.tracker.orientation,self.tracker.body
        people = getattr(body,"people",None)
        if stop:
            self.away = self.away or cut
        elif self.away and people is not None and not len(people):
            # Somebody's back before the grass is no play: ENG - AUT, 28:18, after the header of KANE.
            stop = cut = True
        else:
            self.away = False
        # A shot is rare and kept for good, so wait for the settled direction.
        sure = self.tracker.teams and (mode.manual or (mode.settled and not mode.conflict))
        point = (sample.absolute,sample.lateral) if sample.seen and sample.absolute is not None else None
        if touch is not None and point and not stop and self.keeper_has_it():
            touch = None        # his shirt may look like the attackers'
        self.shots.observe(now,point,touch,self.tracker.direction if sure else None,stop,
                           bool(body) and getattr(body.ball,"discontinuity",False) is True,cut)
        view = getattr(body.pitch,"view",None) if body and not stop else None
        carried = self.last_view.update(now,view,getattr(body,"shift",None) if not stop else None)
        if carried and keeper_down(carried,getattr(body,"lying",()),getattr(body,"people",())):
            self.results.fell(now,1 if carried.field_x>52.5 else -1)
            self.shots.dived(now,1 if carried.field_x>52.5 else -1,self.tracker.direction if sure else None)
        if view:
            spots = [view.ground(x,y) for x,y,near in getattr(body.ball,"airborne",()) if not near]
            self.shots.flying(now,[(float(q[0]),float(q[1])) for q in spots if q],
                              self.tracker.direction if sure else None)

    def follow_plates(self,rgb,touch,now,stop,frozen=False):
        """The players' names show who shoots and when the ball comes at a keeper."""
        sample,mode,body = self.possession.history[-1],self.tracker.orientation,self.tracker.body
        sure = bool(self.tracker.teams) and bool(mode.manual or (mode.settled and not mode.conflict))
        direction = self.tracker.direction if sure else None
        up = (None,None)
        if self.reader:
            if not stop:
                up = tuple(self.plates.observe(rgb))
            self.plates.poll(self.reader[1])
        ball = (sample.absolute,sample.lateral) if sample.seen and sample.absolute is not None else None
        view = getattr(getattr(body,"pitch",None),"view",None) if not stop else None
        point = getattr(getattr(body,"ball",None),"point",None)
        if ball is None and view and isinstance(point,tuple):
            ball = view.ground(*point)
        feet = [(x,y+.46*h,h) for x,y,_,h,*_ in getattr(body,"people",())] if view else ()
        people = [p for x,y,_ in feet if (p:=view.ground(x,y))]
        feet += [(x,y+.46*h,h) for x,y,_,h,*_ in getattr(body,"low",())] if view else ()
        corner = self.corners.observe(now,view,people,self.form.direction() or direction,stop and not frozen,
                                      ball if getattr(getattr(body,"ball",None),"measured",False) is True else None,frozen,
                                      feet=feet,dead=self.dead)
        if corner:
            self.results.corner(*self.corners.done[-1][:2],now)
        self.unnamed.append([len(self.shots.done),now,up,self.tracker.direction if self.tracker.teams else None,
                             ball,touch,stop,sure,corner and self.corners.done[-1],frozen])
        self.tell_form(now)

    def tell_form(self,now,everything=False):
        """Pass on what was seen, in order, as soon as the names in it are known.

        A keeper is often named for less than a second, and the first time his
        name takes longer than that to read.
        """
        form = self.form
        extra = len(form.extra)
        while self.unnamed:
            shots,t,up,way,ball,touch,stop,sure,corner,frozen = self.unnamed[0]
            late = everything or now-t>=NAMING
            names = tuple(None if i is None else self.plates.name(side,i,late) or UNREAD for side,i in enumerate(up))
            if UNREAD in names and not late:
                break
            self.unnamed.popleft()
            form.observe(t,names,way,ball,touch,self.shots.done[:shots],stop,sure,frozen,up)
            if corner:
                form.corner(*corner)        # it may have waited for the direction
        while self.cuts.fresh and (not self.unnamed or self.unnamed[0][1]>self.cuts.fresh[0][0]):
            cut = self.cuts.fresh.pop(0)
            if not form.cut(*cut):
                form.nameless.append((cut[0],form.cut,cut))
        while self.cuts.turned and (not self.unnamed or self.unnamed[0][1]>self.cuts.turned[0][0]+1):
            loss = self.cuts.turned.pop(0)
            if not form.lost_ball(*loss):
                form.nameless.append((loss[0],form.lost_ball,loss))
        while self.duels.fresh and (not self.unnamed or self.unnamed[0][1]>self.duels.fresh[0][0]):
            stop = self.duels.fresh.pop(0)
            if not form.stopped(*stop):
                form.nameless.append((stop[0],form.stopped,stop))
        while self.duels.fresh_lost and (not self.unnamed or self.unnamed[0][1]>self.duels.fresh_lost[0][0]):
            past = self.duels.fresh_lost.pop(0)
            if not form.beaten_by(*past):
                form.nameless.append((past[0],form.beaten_by,past))
        while self.dribbles.fresh and (not self.unnamed or self.unnamed[0][1]>self.dribbles.fresh[0][1]):
            run = self.dribbles.fresh.pop(0)
            if not form.ran_past(*run):
                form.nameless.append((run[1],form.ran_past,run))
        while self.missed.fresh and (not self.unnamed or self.unnamed[0][1]>self.missed.fresh[0][0]):
            miss = self.missed.fresh.pop(0)
            if not form.missed_by(*miss):
                form.nameless.append((miss[0],form.missed_by,miss))
        mode = self.tracker.orientation
        sure = self.tracker.teams and (mode.manual or (mode.settled and not mode.conflict))
        direction = self.tracker.direction if sure else None
        for t,key,distance in form.extra[extra:]:
            if now-t>LONG_AGO:
                self.shots.remember(t,key,distance)     # the keeper was not known then
            else:
                self.shots.add(t,1 if form.squad(key)==form.left else -1,distance,direction)
        form.far.update({(t,key):round(float(d),1) for t,key,d in self.shots.done if isfinite(d)})
        form.follow_passes(now,self.results.results)
        for shot in form.handed:
            self.story.passed(shot)
        form.conceded(now,self.results.results)
        form.left_free(now,self.story.done)
        for shot,kind in form.saves.items():
            if self.told.get(shot)!=kind:
                # A shot is only counted once the direction is sure.
                near = [s[:2] for s in self.shots.done if s[1]==shot[1] and abs(s[0]-shot[0])<4]
                if near:
                    self.told[shot] = kind
                    self.results.from_plate(min(near,key=lambda s:abs(s[0]-shot[0])),kind,now)

    def keeper_has_it(self):
        """The ball is in the keeper's arms or at his feet, and nobody is closer."""
        body = self.tracker.body
        view,ball = getattr(getattr(body,"pitch",None),"view",None),body.ball.point if body else None
        if not view or not isinstance(ball,tuple):
            return False
        people = getattr(body,"people",())
        keeper = find_keeper(view,people)
        if keeper is None or not at_body(ball,keeper):
            return False
        gap = lambda row:hypot(ball[0]-row[0],ball[1]-row[1])/row[3]
        return min(people,key=gap) is keeper

    def follow_results(self,now,stop):
        """Watch the ball after a shot, and whether it is at the keeper."""
        sample,body = self.possession.history[-1],self.tracker.body
        point,held,near = None,False,False
        if sample.seen and sample.absolute is not None and not stop:
            point = sample.absolute,sample.lateral
            view = getattr(getattr(body,"pitch",None),"view",None)
            ball = body.ball.point if body else None
            if view and isinstance(ball,tuple):
                keeper = find_keeper(view,getattr(body,"people",()))
                if keeper is not None:
                    held,near = at_body(ball,keeper),beside(ball,keeper)
        self.results.observe(now,point,held,self.shots.done,self.tracker.direction,stop,near)

    def accept_extra_contacts(self,now,contacts):
        if not self.form.saba_active or self.paused or self.tracker.offline:
            return
        pending = self.saba_blocks.pending
        batch = list(pending)+[c for c in contacts if 0<=now-c[1]<=NAMING]
        pending.clear()
        pending.extend(sorted(batch,key=lambda c:c[1]))
        self.resolve_blocks(now)

    def resolve_blocks(self,now):
        # Never decide a defender's identity ahead of the OCR queue.
        read_until = self.unnamed[0][1] if self.unnamed else now
        self.saba_blocks.resolve(read_until,self.form,self.shots.done)

    def follow_mistakes(self,touch,now,stop):
        """Where everybody stands, for balls lost at the back and free attackers."""
        sample,mode,body = self.possession.history[-1],self.tracker.orientation,self.tracker.body
        sure = len(set(self.tracker.teams or ()))==2 and (mode.manual or (mode.settled and not mode.conflict))
        view = getattr(getattr(body,"pitch",None),"view",None)
        ball = (sample.absolute,sample.lateral) if sample.seen and sample.absolute is not None else None
        players,people,tracked = [],[],[]
        if view and ball and not stop:
            ids = getattr(body,"ids",None)
            feet = {(x,y+.46*body.sizes[x,y][1]):k for (x,y),k in ids.items()
                    if (x,y) in body.sizes} if isinstance(ids,dict) else {}
            tracked = [(i,*p,feet.get((x,y))) for i,x,y in self.tracker.feet() if (p:=view.ground(x,y))]
            players = [(i,x,y) for i,x,y,_ in tracked]
            people = [p for x,y,_,h,*_ in getattr(body,"people",()) if (p:=view.ground(x,y+.46*h))]
        way = self.tracker.direction if sure else None
        if self.form.saba_active:
            self.resolve_blocks(now)
            measured = getattr(getattr(body,"ball",None),"measured",False)
            self.saba_blocks.observe(now,ball if measured and not stop and not getattr(body.ball,"discontinuity",False) else None,
                                     players,way)
        self.mistakes.observe(now,touch,ball,players,people,way,stop)
        self.cuts.observe(now,touch,ball,players,people,self.shots.done,stop)
        self.duels.observe(now,touch,ball,players,way,stop)
        self.dribbles.observe(now,touch,ball,players,way,stop)
        self.midfield.observe(now,touch,ball,players,people,way,stop)
        self.missed.observe(now,touch,ball,players,way,stop)
        self.follow_free_kick(now,ball,players,way,stop)
        owner = getattr(sample,'owner',-1)
        if self.trail is not None:
            self.trail.add(now,touch,owner,getattr(sample,'reason',''),ball,players,people,way,stop,self.shots.done)
        self.weak.observe(now,ball,players,people,way,self.shots.done,stop,owner,touch)
        crossed = {i for t,i in reversed(self.defense.crossings) if 0<=now-t<=.85}
        entered = None
        own_box = False
        if self.entries.events:
            t,key = self.entries.events[-1]
            if 0<=now-t<=1.2:
                origin = self.entries.origin(t,key,now)
                own_box = origin=="sendiri"
                if origin=="serangan":
                    entered = "ab".index(key)
        reliable = (not own_box and getattr(sample,"confidence",0)>=.65 and
                    getattr(sample,"reason","") not in ("Diperebutkan","Lintasan terputus"))
        self.exposures.observe(now,ball,tracked,people,way,owner,stop,
                               crossed=crossed,entered=entered,touch=touch,reliable=reliable)

    def follow_story(self,now,stop):
        """Where ball and players are, kept until the board shows whether it became a goal."""
        sample,body = self.possession.history[-1],self.tracker.body
        view = getattr(getattr(body,"pitch",None),"view",None) if not stop else None
        ball = (sample.absolute,sample.lateral) if sample.seen and None not in (sample.absolute,sample.lateral) else None
        players,people = [],[]
        if view:
            for i,group in enumerate(self.tracker.visible or ()):
                for x,y in group:
                    if (x,y) in body.sizes and (p := view.ground(x,y+.46*body.sizes[x,y][1])):
                        players.append((i,*map(float,p),body.ids.get((x,y))))
            people = [tuple(map(float,p)) for x,y,_,h,*_ in getattr(body,"people",()) if (p := view.ground(x,y+.46*h))]
        self.story.observe(now,ball,players,people,stop,self.sure_direction(),self.plates.now)
        self.support.observe(now,ball,players,self.sure_direction(),stop)
        self.story.follow(self.shots.done,self.corners.done,self.sure_direction(),now)

    def follow_free_kick(self,now,ball,players,way,stop):
        self.free.observe(now,ball,players,way,stop)
        fresh,self.free.fresh = self.free.fresh,None
        if fresh and fresh[2]<=KICK_NEAR:
            self.weak.queue.append((KICK,1-fresh[1],fresh[2]))
        if self.free.counted and self.free.done[-1][2]<=KICK_NEAR:
            _,key,far,_ = self.free.done[-1]
            self.weak.kick = now,"ab".index(key),far

    def sure_direction(self):
        """Where team a attacks, or None while that may still change."""
        mode = self.tracker.orientation
        return self.tracker.direction if self.tracker.teams and (mode.manual or (mode.settled and not mode.conflict)) else None

    def find_header(self,now,stop):
        body = self.tracker.body
        if not body or not self.tracker.teams:
            return None
        ball = body.ball
        measured = ball.measured is True and isinstance(ball.point,tuple) and ball.method!="Prediksi"
        players = [(i,x,y,body.sizes[x,y][1]) for i,group in enumerate(self.tracker.visible or ())
                   for x,y in group if (x,y) in body.sizes]
        return self.headers.observe(now,ball.point if measured else None,body.shift,players,stop)

    def head_shot(self,header):
        view = self.tracker.body.pitch.view if header else None
        found = at_goal(view.ground,*header[2:]) if view else None
        if not found:
            return
        side,distance = found
        mode = self.tracker.orientation
        sure = mode.manual or (mode.settled and not mode.conflict)
        # A defender heading the ball towards his own goal is not a shot.
        if sure and header[1] is not None and header[1]!=(0 if side==self.tracker.direction else 1):
            return
        self.shots.add(header[0],side,distance,self.tracker.direction if sure else None)

    def ball_touch(self):
        """Team on the ball now, from confirmed control or clear closeness."""
        body = self.tracker.body
        sample = self.possession.history[-1]
        if sample.owner>=0:
            return sample.owner
        if sample.reason in ("Diperebutkan","Bola bebas","Lintasan terputus"):
            return None
        if not body or not self.tracker.teams or not self.tracker.visible or not all(self.tracker.visible):
            return None
        ball = body.ball
        if ball.measured is not True or not isinstance(ball.point,tuple) or ball.method=="Prediksi":
            return None
        points = [(i,x,y) for i,group in enumerate(self.tracker.visible) for x,y in group]
        return nearby_team(ball.point,points,{xy:h for xy,(_,h) in body.sizes.items()})

    fields = ("gelombang_a","gelombang_b","pergantian_per_menit",
              "rata_maju_a","rata_maju_b","estimasi_telat_a","estimasi_telat_b",
              "tempo_rata","intensitas","tren","valid_persen","deteksi_4_persen",
              "dua_tim_persen","perubahan_arah","status_data","jarak_tren_detik") + PossessionTracker.fields + (
              "level_analisis","fokus_analisis","status_tayangan","jeda_persen") + PossessionTracker.territory_fields + (
              "momentum_a","momentum_b","kesimpulan")

    @staticmethod
    def territorial_summary(data):
        if data["status_data"]=="Jeda":
            return "Jeda: "+data["status_tayangan"]
        if "kiri_pct" not in data:
            return "Cakupan wilayah belum cukup"
        if "wilayah_a_pct" not in data:
            labels = ("kiri","tengah","kanan")
            shares = (data["kiri_pct"],data["tengah_pct"],data["kanan_pct"])
        else:
            labels = ("pertahanan kita","tengah","pertahanan lawan") if "tim_kita" in data else (
                "pertahanan A","tengah","pertahanan B")
            shares = (data["wilayah_a_pct"],data["tengah_pct"],data["wilayah_b_pct"])
        if max(shares)>=50:
            text = "Bola lebih sering di "+labels[shares.index(max(shares))]
        else:
            text = "Tidak ada wilayah dominan"
        if data["status_bola"]=="Data kurang":
            return text+"; pola belum pasti"
        return text+"; "+data["status_bola"]

    @staticmethod
    def analysis_level(data,both,pause):
        if pause:
            return 0,pause
        if "zona" in data:
            if (data["status_bola"]!="Data kurang" and data["valid_persen"]>=70
                    and data.get("penguasaan_valid_pct",0)>=70):
                return 5,"Pola terkonfirmasi"
            return 4,"Penguasaan saat ini"
        if "zona_kiri" in data:
            return 3,"Lokasi bola"
        if both:
            return 2,"Pergerakan pemain"
        return 1,"Aktivitas kamera"

    @staticmethod
    def quality_label(percent):
        if percent < 50:
            return "Data kurang"
        if percent < 70:
            return "Rendah"
        return "Cukup" if percent < 85 else "Baik"

    def metrics(self, seconds=60, end=None, trend=True):
        if not self.samples:
            return {}
        # The dashboard, preview and CSV often request the same live window.
        if end is None and self.last is not None:
            key = (seconds,trend)
            if key not in self._live:
                self._live[key] = self.metrics(seconds,self.last,trend)
            return self._live[key].copy()
        end = self.samples[-1][0] if end is None else end
        start = end-seconds
        waves, late = [0,0], [0,0]
        total, duration = [0.,0.], [0.,0.]
        previous = side = None
        streak = delayed = coverage = 0.
        turns = interval_turns = 0
        support = recovery = 0.
        had_wave = False
        last = start-10
        for t,dt,m in self.samples:
            if t > end:
                continue
            if not m or not dt or t-last > .55:
                previous = side = None
                streak = delayed = 0.
            if not m or not dt:
                continue
            last = t
            if t > start:
                coverage += min(dt,t-start)
            i = m.attacking_side()
            if i != side:
                side, streak, delayed = i, 0., 0.
            if i is None:
                continue
            streak += dt
            if streak < .49:
                continue
            if streak-dt < .49:
                if t > start:
                    waves[i] += 1
                    turns += previous is not None and previous != i
                    if previous is not None and previous!=i and had_wave:
                        interval_turns += 1
                    had_wave = True
                previous = i
            if t > start:
                elapsed = min(dt,t-start)
                duration[i] += elapsed
                total[i] += elapsed*m.forward[i]
                forward,retreat = m.collective_motion(i)
                support += elapsed*forward
                recovery += elapsed*retreat
            # One proxy event per wave: opponents still advancing for a second.
            if delayed < 1:
                delayed = delayed+dt if m.forward[1-i] else 0.
                if delayed >= 1 and t > start:
                    late[1-i] += 1
        tempos = [v for t,v in self.tempo if start < t <= end and v is not None]
        tempo = round(sum(tempos)/len(tempos),1) if tempos else ""
        quality = [q for q in self.quality if start < q[0] <= end]
        result = {"tempo_rata":tempo, "valid_persen":min(100,round(100*coverage/seconds,1)),
                  "tren":"Data kurang"}
        result["valid_detik"] = coverage
        result["pergantian"] = turns
        result["pergantian_interval"] = interval_turns
        result["durasi_maju"] = duration
        result["dukungan_d"] = support
        result["pemulihan_d"] = recovery
        result["gelombang_interval"] = waves
        result["kualitas"] = self.quality_label(100*coverage/seconds+1e-8)
        if quality:
            detection = round(100*sum(q[1] for q in quality)/len(quality))
            both = round(100*sum(q[2] for q in quality)/len(quality))
            result.update(deteksi_4_persen=detection,dua_tim_persen=both,
                          perubahan_arah=sum(q[3] for q in quality))
        if self.samples[0][0] > start+.5:
            result["status_data"] = "Mengisi"
        elif coverage+1e-8 < seconds*.5:
            result["status_data"] = ("Pemain kurang" if quality and detection < 30 else
                                     "Dua tim jarang terlihat" if quality and both < 30 else
                                     "Gerak valid di bawah 50%")
        elif end-last > 4:
            result["status_data"] = "Pelacakan terputus"
        else:
            result["status_data"] = "Valid"
        recent = quality and end-quality[-1][0]<=.55
        pause = quality[-1][4] if recent else ""
        if pause:
            result["status_data"] = "Jeda"
        result.update(self.possession.metrics(seconds,end,self.tracker.teams,result["status_data"]=="Valid"))
        result["status_tayangan"] = pause or ("Aktif" if recent else "Tidak diketahui")
        if quality:
            result["jeda_persen"] = round(100*sum(bool(q[4]) for q in quality)/len(quality),1)
        result["level_analisis"],result["fokus_analisis"] = self.analysis_level(
            result,recent and quality[-1][2],pause)
        result["kesimpulan"] = self.territorial_summary(result)
        if result["status_data"] != "Valid":
            return result
        if "wilayah_a_pct" in result:
            # Middle-third time and windows without runs contribute neutrally.
            field = result["wilayah_b_pct"]+.5*result["tengah_pct"]
            runs = 100*duration[0]/sum(duration) if sum(duration) else 50.
            score = round(.65*field+.35*runs)
            result.update(momentum_a=score,momentum_b=100-score)
        avg = [round(n/d,1) if d else "" for n,d in zip(total,duration)]
        rate = round(turns*60/seconds,1)
        index, label = "", "Data kurang"
        if tempos:
            index = round(.5*tempo + 30*min(1,2.5*sum(duration)/coverage) + 20*min(1,rate/3))
            if trend:
                for distance in (seconds,2*seconds):
                    prior = self.metrics(seconds,end-distance,False).get("intensitas","")
                    if prior != "":
                        result["jarak_tren_detik"] = distance
                        delta = index-prior
                        label = "Meningkat" if delta >= 5 else "Menurun" if delta <= -5 else "Stabil"
                        break
        result.update(zip(self.fields, (*waves,rate,*avg,*late,tempo,index,label)))
        return result

    def played(self,seconds,end):
        """Seconds of the window without a replay, a stop or a blocked video."""
        paused = 0.
        before = end-seconds
        for t,_,_,_,reason in self.quality:
            if end-seconds<t<=end:
                paused += min(1.,t-before) if reason else 0.
                before = t
        return max(0.,seconds-paused)

    def openness(self, seconds=60, end=None, trend=True):
        """Rolling movement estimate. Only compare non-overlapping full minutes."""
        if end is None and self.last is not None:
            key = ("openness",seconds,trend,self.form.saba_active)
            if key not in self._live:
                self._live[key] = self.openness(seconds,self.last,trend)
            return self._live[key].copy()
        result = dict(keterbukaan="Mengisi",skor_keterbukaan="",tren_keterbukaan="",
                      keyakinan_keterbukaan="-",arah_gerak="",cakupan_gerak=0,
                      pergantian_gerak=0,dasar_keterbukaan="",
                      saling_serang="",ganti_serangan="",jarak_serangan="",menyerang_sendiri="",
                      detik_dinilai="")
        if not self.samples:
            return result
        if end is None:
            end = self.samples[-1][0]
        # Known from the ball alone, so also when too little running was seen.
        # What counts as quick is only known for a whole minute.
        if seconds==60:
            result.update(attack_exchange(self,end))
            result.update(five_points(self,end,result))
        data = self.metrics(seconds,end,False)
        result.update(cakupan_gerak=data["valid_persen"])
        # A replay hides the match but does not change how it was played. Half of
        # the logged minutes without a score had 20 seconds of running measured.
        # With less than 25 seconds the score strays too far from the whole minute.
        if self.samples[0][0]>end-seconds+.5:       # a replay does not fill the window either
            return result
        played = self.played(seconds,end)
        enough = data["valid_detik"]+1e-8>=max(seconds/2.4,.5*played)
        if data["status_data"]!="Valid" and not (enough and data["status_data"] in ("Jeda","Gerak valid di bawah 50%")):
            if data["status_data"]!="Mengisi":
                result["keterbukaan"] = "Jeda" if data["status_data"]=="Jeda" else "Data kurang"
            if (result["keterbukaan"]=="Data kurang" and seconds==60 and self.form.saba_active and played>=seconds/2
                    and not data.get("perubahan_arah",0) and self.sure_direction() is not None):
                self.seen_threats(result,end,played)
            return result
        if data.get("perubahan_arah",0):
            result["keterbukaan"] = "Data kurang"
            return result
        coverage = data["valid_detik"]
        turns = data["pergantian_interval"]
        a,b = data["durasi_maju"]
        active = a+b
        # Short bursts need sustained support; use observed time, excluding gaps.
        balance = 2*min(a,b)/active if active else 0.
        # Measured with real running speeds: a team pushes up in a sixth of the
        # time, and the sides change about twice a minute.
        exchange = min(1.,turns*60/coverage/3)*(.5+.5*balance)
        scale = max(active,.12*coverage)
        factors = [(30,exchange),(15,data["dukungan_d"]/scale),
                   (15,data["pemulihan_d"]/scale)]
        if data["tempo_rata"]!="":
            factors.append((20,data["tempo_rata"]/100))
        formation = mapped = 0.
        for sample in reversed(self.possession.history):
            if sample.time<=end-seconds:
                break
            if sample.time>end or not sample.dt or sample.formation is None:
                continue
            dt = min(sample.dt,sample.time-end+seconds)
            x,y = sample.formation
            mapped += dt
            if x*y<0:
                formation += dt*min(1.,min(abs(x),abs(y))/3)
        if mapped>=played*.3:
            factors.append((10,formation/mapped))
        # As in possession.metrics, but a replay is no time without a known owner.
        owned = [s for s in self.possession.history if end-seconds<s.time<=end and s.owner>=0
                 and (s.confirmed_at is None or s.confirmed_at<=end)]
        ball = bool(owned) and sum(min(s.dt,s.time-end+seconds) for s in owned)+1e-8>=.5*played
        if ball:
            entries = sum(s.entry for s in owned)
            factors.append((10,min(1.,entries*60/played/5)))
        score = round(100*sum(w*min(1,max(0,v)) for w,v in factors)/sum(w for w,v in factors))
        two_way = turns>=2 and min(a,b)>=max(.5,.02*coverage,.15*active)
        one_way = active>=.06*coverage and min(a,b)<.15*active
        boxes = self.boxes.stats(seconds,end)
        # Confirmed entries at both ends reinforce, but cannot replace, transitions.
        # A defending side playing the ball in its own box is not an attack.
        attacks = self.entries.count("serangan",seconds,end)
        both_ends = max(min(boxes["pemain_masuk_a"] or 0,boxes["pemain_masuk_b"] or 0),min(attacks))
        if two_way and both_ends:
            score = min(100,score+min(6,2*both_ends))
        if not two_way:
            score = min(score,64)
        if one_way:
            score = max(35,score)
        # Attacks at both ends in turn are open play, also when the runs were missed.
        swinging = result["saling_serang"] in ("YA","CEPAT")
        alone = result["menyerang_sendiri"]
        if alone:       # the other team ran forward too, but never attacked
            score = min(score,64)
        if swinging:
            score = max(65 if result["saling_serang"]=="CEPAT" else 50,score)
        basis = "Gerak + bola" if ball or swinging or alone else "Gerak pemain"
        calibrated = seconds==60 and self.form.saba_active
        if calibrated:
            if self.sure_direction() is None:
                result["keterbukaan"] = "Data kurang"
                return result
            shots = self.shots.during(end-60,end)
            runners = tuple(boxes["pemain_masuk_"+k] for k in "ab")
            score,basis = saba_openness(score,turns,runners,attacks,(shots["a"],shots["b"]))
        state = "Terbuka" if score>=65 else "Sedang" if score>=35 else "Tertutup"
        direction = "Dua arah" if two_way else "Belum konsisten"
        if one_way:
            teams = self.tracker.teams or ("Tim A","Tim B")
            direction = "Satu arah · "+teams[int(b>a)]
        elif active<.02*coverage:
            direction = "Minim gerak maju"
        if swinging:
            direction = "Dua arah"
        elif alone:
            direction = "Satu arah · "+self.tracker.teams["ab".index(alone)]
        if calibrated:
            if state=="Terbuka":
                direction = "Dua arah"
            elif basis=="Cakupan kotak terbatas":
                direction = "Belum konsisten"
        confidence = "Rendah" if coverage<seconds*.7 else "Sedang"
        if ball and coverage>=seconds*.85 and data.get("penguasaan_valid_pct",0)>=70:
            confidence = "Tinggi"
        if calibrated and basis=="Cakupan kotak terbatas":
            confidence = "Rendah"
        result.update(keterbukaan=state,skor_keterbukaan=score,arah_gerak=direction,detik_dinilai=round(played),
                      pergantian_gerak=turns,keyakinan_keterbukaan=confidence,
                      dasar_keterbukaan=basis)
        if seconds==60 and trend:
            before = self.openness(60,end-60,False)
            previous = before["skor_keterbukaan"]
            # Parts of a minute differ by ten points without any change in play.
            if previous!="" and min(played,before["detik_dinilai"])>=50:
                diff = score-previous
                result["tren_keterbukaan"] = "Naik" if diff>=5 else "Turun" if diff<=-5 else "Stabil"
        return result

    def seen_threats(self,result,end,played):
        """Open play can be told from the threats alone. Without the running there is no score, and never "closed"."""
        boxes,shots = self.boxes.stats(60,end),self.shots.during(end-60,end)
        seen = saba_seen([boxes["pemain_masuk_"+k] for k in "ab"],self.entries.count("serangan",60,end),(shots["a"],shots["b"]))
        if seen=="ab":
            result.update(keterbukaan="Terbuka",arah_gerak="Dua arah",keyakinan_keterbukaan="Rendah",
                          detik_dinilai=round(played),dasar_keterbukaan="Ancaman di kedua kotak")
        elif seen:
            result["dasar_keterbukaan"] = f"{ONLY} · {self.tracker.teams['ab'.index(seen)]}"

    def interval_evidence(self,end):
        """Use only contiguous projected tracks; never connect a cut or a missing ID."""
        totals = {"pemain":0.,"bola":0.,"formasi":0.}
        times = dict.fromkeys(totals,0.)
        shifts = [0,0]
        switches = 0
        side = previous = None
        duration = distance = 0.
        counted = False
        for s in self.possession.history:
            if not end-15<s.time<=end:
                continue
            dt = min(s.dt,s.time-end+15)
            for key,value,scale in (("pemain",s.player_speed,48),("bola",s.ball_speed,12)):
                if value is not None:
                    totals[key] += dt*min(100,100*value/scale)
                    times[key] += dt
            if not dt or s.formation is None:
                side = previous = None
                continue
            a,b = s.formation
            totals["formasi"] += dt*min(100,(abs(a)+abs(b))*12.5)
            times["formasi"] += dt
            current = 0 if a>.6 and b<-.6 else 1 if b>.6 and a<-.6 else None
            if current!=side:
                side,duration,distance = current,0.,0.
                counted = False
            if side is None or counted:
                continue
            duration += dt
            distance += min(abs(a),abs(b))*dt
            if duration>=.55 and distance>=1.2:
                shifts[side] += 1
                switches += previous is not None and previous!=side
                previous = side
                counted = True
        scores = {key:round(totals[key]/seconds,1) if seconds>=3 else ""
                  for key,seconds in times.items()}
        return scores,shifts,switches,times["formasi"]

    def reached(self,end):
        """Per team how many attacks of this match reached the box, and how many there were."""
        found = {}
        for key in "ab":
            attacks = [a for t,k,kind,a in self.attacks.done if k==key and kind=="serangan" and t<=end]
            found[key] = attempts(attacks,[t for t,k in self.entries.events if k==key and t<=end
                                           and self.entries.origin(t,k,end)=="serangan"])
        return found

    def reach_stats(self,end):
        """Also the attacks of which only the ball going into the box was seen."""
        result = {}
        for key,(entered,tried) in self.reached(end).items():
            result.update({f"sampai_kotak_{key}":entered,f"serangan_lengkap_{key}":tried})
        return result

    def board_stats(self):
        a,b,minute = self.board or ("","","")
        return {"gol_papan_a":a,"gol_papan_b":b,"menit_papan":minute}

    def aimed(self):
        """Shots on target that were seen: time and team."""
        return [(t,k) for t,k,_ in self.shots.done if self.results.results.get((t,k)) in ("gol","ditangkap","ditepis")]

    def count_saves(self,counted,goals,order,now):
        """counted: shots on target of a and b by the game's own number; goals: theirs on the scoreboard.

        A later goal whose shot was missed would take a save away, so saves that stood for a
        minute stay. Not sooner: the scoreboard follows a goal later than the game's own count.
        When that count itself falls it had been read wrongly, and nothing is certain.
        """
        old = self.saved if self.saved and self.saved[1]==order else (None,order,(None,None),(0,0))
        pairs,held,certain = [],[],[]
        for key,conceded,row,sure in zip("ba",goals[::-1],old[2],old[3]):
            saves = max(0,counted[key]-conceded)
            if row and counted[key]<row[3]:
                sure = 0
            if row is None or row[:2]!=(conceded,saves):
                row = conceded,saves,now,counted[key]
            elif now-row[2]>=60:
                sure = max(sure,saves)
            pairs.append((conceded,max(saves,sure)))
            held.append(row)
            certain.append(sure)
        self.saved = tuple(pairs),order,tuple(held),tuple(certain)

    def keeper_report(self,end):
        """The verdict on both keepers with the reason."""
        found = keeper_grades(self.results.stats(end,self.shots.done),self.weak.goals,self.weak.beaten,end,
                              self.saved and self.saved[0],self.keepers,self.board and self.board[:2])
        self.keepers = tuple(word for word,_ in found)
        return found

    def quality_report(self,end):
        """How well each team attacks and defends: columns, and both verdicts with their reasons."""
        stats = {**self.attacks.stats(end),**self.reach_stats(end),**lane_stats(self.attacks.done,end),
                 **self.shots.stats(end),**self.results.stats(end,self.shots.done),
                 **self.mistakes.stats(end),**self.weak.stats(end),**self.board_stats()}
        attack,guard = attack_grades(stats,self.verdicts[0]),defence_grades(stats,self.verdicts[1])
        self.verdicts = tuple(word for word,_ in attack),tuple(word for word,_ in guard)
        columns = {key:value for key,value in stats.items() if key.startswith(("sampai_kotak","serangan_lengkap","lewat_","tembus_","gol_papan_","menit_papan"))}
        columns.update(quality_columns(stats,attack,guard))
        columns.update(keeper_columns(self.keeper_report(end)))
        columns.update(self.story.stats(end))
        return columns,attack,guard

    def report_15(self,end):
        """Attacks and box entries say who attacks when the ball holder is unclear."""
        result = self.movement_report(end)
        mode = self.tracker.orientation
        if (result["pola"]=="JEDA" or not self.tracker.teams
                or not (mode.manual or (mode.confirmed and not mode.conflict))):
            return result
        teams,start = self.tracker.teams,end-15
        attacks = self.attacks.during(start,end,self.tracker.direction)
        entries = [sum(start<t<=end and k==key and self.entries.origin(t,k,end)=="serangan"
                       for t,k in self.entries.events) for key in "ab"]
        # Some crossings are only seen by following the whole attack.
        entries = [max(n,sum(a.entered is not None and start<a.entered<=end for a in attacks[key]))
                   for n,key in zip(entries,"ab")]
        seen = self.shots.during(start,end)
        shots = [seen[key] for key in "ab"]
        active = [bool(entries[i] or attacks[key] or shots[i]) for i,key in enumerate("ab")]
        def describe(i):
            text = "belum masuk kotak"
            if entries[i]:
                text = "bola masuk kotak"+(f" {entries[i]} kali" if entries[i]>1 else "")
            return text+(f", {shots[i]} tembakan" if shots[i] else "")
        def certain(i):
            return bool(entries[i] or shots[i]) or any(a.votes(0 if a.side==self.tracker.direction else 1)[0]>=2
                                           for a in attacks["ab"[i]])
        if all(active):
            sure = certain(0) and certain(1)
            result.update(pola="SALING SERANG",menyerang="Keduanya",bertahan="Bergantian",
                          dasar="Serangan dan bola masuk kotak",
                          kesimpulan=f"Kedua tim menyerang. {teams[0]}: {describe(0)}. {teams[1]}: {describe(1)}.")
        elif any(active):
            i = int(active[1])
            sure = certain(i)
            if result["pola"]=="INDIKASI POSSESSION" and not entries[i] and not shots[i] and result["kesimpulan"].startswith(teams[1-i]):
                # A short attack that ended with the other side keeping the ball.
                result.update(keyakinan="SEDANG" if sure else "RENDAH",dasar="Serangan dan kontrol parsial",
                              kesimpulan=f"{teams[i]} sempat menyerang, belum masuk kotak. "
                                         f"{teams[1-i]} menguasai bola di belakang.")
                return result
            result.update(pola="SERANGAN TERLIHAT",menyerang=teams[i],bertahan=teams[1-i],
                          dasar="Serangan dan bola masuk kotak",
                          kesimpulan=f"{teams[i]} menyerang, {describe(i)}.")
        elif (result["keyakinan"]=="RENDAH" and result["wilayah_pct"]>=40
                and result["pola"] not in ("INDIKASI POSSESSION","WILAYAH BOLA")):
            sides = self.ball_sides(start,end)
            where = max(range(3),key=lambda j:sides[j])
            result.update(pola="WILAYAH BOLA",menyerang="",bertahan="",dasar="Posisi bola")
            if sides[1]>=.65*sum(sides):
                sure = result["wilayah_pct"]>=50
                result["kesimpulan"] = "Belum ada serangan. Bola lebih banyak di tengah."
            else:
                # Near a goal with nobody seen on the ball it may be an attack.
                sure = False
                place = ("di daerah "+teams[0],"di tengah","di daerah "+teams[1])[where]
                result["kesimpulan"] = f"Bola lebih banyak {place}. Kontrol belum pasti."
        else:
            return result
        result["keyakinan"] = "SEDANG" if sure else "RENDAH"
        return result

    def ball_sides(self,start,end):
        """Seconds the ball was seen in team a's third, midfield, and team b's third."""
        sides = [0.,0.,0.]
        for s in self.possession.history:
            if start<s.time<=end and s.seen and s.absolute is not None:
                x = s.absolute if self.tracker.direction==1 else 105-s.absolute
                sides[0 if x<35 else 1 if x<=70 else 2] += s.dt
        return sides

    def movement_report(self,end):
        """Summarize the completed interval, not the last observed frame."""
        start = end-15
        teams = self.tracker.teams or ("Tim A","Tim B")
        data = self.metrics(15,end,False)
        scores,shifts,switches,formation_time = self.interval_evidence(end)
        motion = data.get("valid_detik",0)+1e-8>=7.5
        territory = "kiri_pct" in data
        result = dict(tim_a=teams[0],tim_b=teams[1],gelombang_a="",gelombang_b="",
                      menyerang="",bertahan="",pola="BELUM TERKONFIRMASI",
                      keyakinan="RENDAH",gerak_pct=data.get("valid_persen",0),
                      kontrol_pct=data.get("penguasaan_valid_pct",0),
                      kontrol_terlihat_pct=data.get("penguasaan_valid_pct",0),
                      wilayah_pct=data.get("cakupan_wilayah_pct",0),
                      kiri_pct=data.get("kiri_pct",""),tengah_pct=data.get("tengah_pct",""),
                      kanan_pct=data.get("kanan_pct",""),
                      formasi_d=round(formation_time,1),formasi_a=shifts[0],formasi_b=shifts[1],
                      pergantian=data.get("pergantian_interval",0) if motion else "",
                      laju_pemain=scores["pemain"],progres_bola=scores["bola"],
                      gerak_formasi=scores["formasi"],
                      dasar="Data terbatas",kesimpulan="Gerak kedua tim belum cukup terbaca.",
                      jeda_detik=0.,alasan_jeda="")
        paused = 0.
        reasons = {}
        previous = start
        for t,_,_,_,reason in self.quality:
            if start<t<=end:
                if reason:
                    paused += min(.35,t-previous)
                    reasons[reason] = reasons.get(reason,0.)+min(.35,t-previous)
                previous = t
        ranked = sorted(reasons.items(),key=lambda item:-item[1])
        result.update(jeda_detik=round(paused,1),
                      alasan_jeda="; ".join(f"{name} {seconds:.1f}d" for name,seconds in ranked))
        if paused>=7.5:
            result.update(pola="JEDA",dasar="Tayangan",keyakinan="-",kesimpulan=f"Sebagian besar interval terhenti atau berganti kamera (terbanyak: {ranked[0][0]}).")
            return result
        a,b = data.get("gelombang_interval",(0,0))
        runs = data.get("durasi_maju",(0,0))
        if motion and self.tracker.teams:
            result.update(gelombang_a=a,gelombang_b=b,dasar="Estimasi gerak pemain",keyakinan="SEDANG")
        zones = [[0.,0.,0.],[0.,0.,0.]]
        pressure,counters = [0.,0.],[0,0]
        pressing = [0.,0.]
        advancing = {t:m.attacking_side() for t,dt,m in self.samples if start<t<=end and dt and m}
        for s in self.possession.history:
            if not start<s.time<=end or s.owner<0 or not s.zone or (s.confirmed_at and s.confirmed_at>end):
                continue
            dt = min(s.dt,s.time-start)
            zones[s.owner][s.zone-1] += dt
            if s.zone<=2 and s.close_opponent and advancing.get(s.time)==1-s.owner:
                pressing[1-s.owner] += dt
            pressure[s.owner] += dt*s.pressure
            counters[s.owner] += int(s.counter)
        # The ball is often hidden for a moment while the same team keeps it.
        hidden = [s for s in self.possession.history if start<s.time<=end
                  and (s.owner<0 or s.confirmed_at and s.confirmed_at>end)]
        bridged = 0.
        for s,held in zip(hidden,self.holder.during([s.time for s in hidden],end)):
            if not held:
                continue
            dt = min(s.dt,s.time-start)
            bridged += dt
            x = s.absolute if s.absolute is not None else held[1]
            if x is not None:
                x = relative(x,self.tracker.direction if held[0]==0 else -self.tracker.direction)
                zones[held[0]][0 if x<35 else 1 if x<70 else 2] += dt
        seen_control = result["kontrol_pct"]
        result["kontrol_pct"] = min(100,round(seen_control+100*bridged/15,1))
        control = sum(map(sum,zones))>=7.5-1e-8
        # Partial control in the defensive third vetoes motion-only attacks.
        if not control and self.tracker.teams:
            i = int(zones[1][0]>zones[0][0])
            if zones[i][0]>=1.5 and zones[i][0]>=.65*sum(map(sum,zones)) and max(z[2] for z in zones)<.5:
                result.update(pola="INDIKASI POSSESSION",dasar="Kontrol parsial",keyakinan="RENDAH",
                              kesimpulan=f"{teams[i]} terlihat menguasai bola di belakang.")
                return result
        if control:
            result.update(dasar="Bola dan gerak pemain" if motion else "Kontrol bola",
                          keyakinan="TINGGI" if motion and seen_control>=70 else "SEDANG")
        if not self.tracker.teams or not (control or motion):
            if territory:
                shares = (data["kiri_pct"],data["tengah_pct"],data["kanan_pct"])
                names = ("kiri","tengah","kanan")
                if "wilayah_a_pct" in data and self.tracker.teams:
                    shares = (data["wilayah_a_pct"],data["tengah_pct"],data["wilayah_b_pct"])
                    names = ("pertahanan "+teams[0],"tengah","pertahanan "+teams[1])
                index = shares.index(max(shares))
                location = (f"Bola {shares[index]:.0f}% di {names[index]}." if shares[index]>=50
                            else "Bola tersebar di beberapa wilayah.")
                result.update(pola="WILAYAH BOLA",dasar="Posisi bola",kesimpulan=location+" Kontrol belum pasti.")
            if self.tracker.teams and formation_time>=3 and (switches or (max(shifts) and not min(shifts))):
                result["dasar"] = "Estimasi formasi"
                if switches:
                    result.update(pola="GERAK BERGANTIAN",
                                  kesimpulan="Kedua formasi bergantian maju dan mundur.")
                elif not min(shifts):
                    i = int(shifts[1]>shifts[0])
                    result.update(pola="FORMASI MAJU",
                                  kesimpulan=f"{teams[i]} maju, {teams[1-i]} mundur. Kontrol belum pasti.")
            elif self.tracker.teams and not territory and max(runs)>=1 and not min(runs):
                i = int(runs[1]>runs[0])
                result.update(pola="GERAK MAJU",dasar="Gerak parsial",
                              kesimpulan=f"{teams[i]} sempat maju, {teams[1-i]} mundur. Serangan belum pasti.")
            return result
        def attack(i,pattern):
            result.update(pola=pattern,menyerang=teams[i],bertahan=teams[1-i],
                          kesimpulan=f"{teams[i]} menyerang, {teams[1-i]} bertahan.")
        if not control:
            result["keyakinan"] = "RENDAH"
        if max(runs)>0 and min(runs)==0:
            i = int(runs[1]>runs[0])
            result["kesimpulan"] = f"{teams[i]} maju, {teams[1-i]} mundur. Serangan belum pasti."
        else:
            result["kesimpulan"] = "Belum ada pola serangan yang jelas."
        if motion and a and b and data["pergantian_interval"] and min(z[2] for z in zones)>=1 and control:
            i = int(b>a)
            result.update(pola="SALING SERANG",menyerang="Keduanya",bertahan="Bergantian",
                          kesimpulan="Kedua tim bergantian menyerang, relatif seimbang.")
            if (max(a,b)>=3*min(a,b) and runs[i]>=1.5*runs[1-i]
                    and zones[i][2]>=zones[1-i][2]
                    and not (shifts[1-i] and not shifts[i])):
                result.update(pola="SERANGAN DOMINAN",menyerang=teams[i],bertahan="Bergantian",
                              kesimpulan=f"{teams[i]} dominan, {teams[1-i]} sesekali membalas.")
            elif a!=b:
                result["kesimpulan"] = f"Saling serang. {teams[i]} lebih sering maju."
        elif control:
            i = int(zones[1][2]>zones[0][2])
            if pressure[i]>=1:
                attack(i,"TEKANAN BERUNTUN")
            elif counters[i]:
                attack(i,"SERANGAN BALIK")
            elif zones[i][2]>=2 and (runs[i]>0 or shifts[i]) and zones[1-i][2]<1:
                attack(i,"SERANGAN SATU ARAH")
            else:
                i = int(sum(zones[1])>sum(zones[0]))
                back,mid,_ = zones[i]
                if back+mid>=5:
                    result.update(pola="POSSESSION" if back>=mid else "BUILD UP",
                                  kesimpulan=teams[i]+(" menguasai bola di belakang." if back>=mid
                                                      else " membangun serangan dari tengah."))
                    if pressing[1-i]>=1.5:
                        result.update(pola="INDIKASI PRESSING",keyakinan="SEDANG",
                                      kesimpulan=f"{teams[1-i]} menekan saat {teams[i]} menguasai bola.")
        elif max(runs)>0 and min(runs)==0:
            result["pola"] = "GERAK MAJU"
        elif a and b and data["pergantian_interval"]:
            result.update(pola="GERAK BERGANTIAN",kesimpulan="Kedua tim maju bergantian. Kontrol belum pasti.")
        elif not any(runs) and data["valid_detik"]>=10.5:
            result.update(pola="TERTUTUP",kesimpulan="Kedua tim minim gerakan menyerang.")
        if result["pola"]=="BELUM TERKONFIRMASI":
            result["keyakinan"] = "RENDAH"
            if max(runs)>0 and not min(runs):
                result["pola"] = "GERAK MAJU"
        if result["pola"]=="GERAK MAJU" and not control:
            i = int(runs[1]>runs[0])
            if shifts[1-i] and not shifts[i]:
                result.update(pola="GERAK CAMPURAN",menyerang="",bertahan="",keyakinan="RENDAH",
                              dasar="Gerak dan formasi",kesimpulan="Arah lari dan pergeseran formasi berbeda.")
            elif shifts[i] and not shifts[1-i]:
                result["dasar"] = "Estimasi gerak dan formasi"
        return result

    def live_phase(self):
        if self.paused:
            return "JEDA"
        mode = self.tracker.orientation
        if not mode.manual and (mode.conflict or not mode.confirmed):
            return "Arah belum pasti"
        if not self.possession.history or not self.tracker.teams:
            return "Permainan aktif"
        s = self.possession.history[-1]
        if s.owner<0 and s.seen and s.reason.startswith("Dekat "):
            return f"Bola dekat {s.reason[6:]} · Kontrol belum pasti"
        if s.owner<0 or not s.zone or not s.seen:
            return "Permainan aktif · Kontrol belum pasti"
        phase = ("Possession belakang","Build-up","Sepertiga akhir")[s.zone-1]
        if s.pressure:
            phase = "Tekanan"
        elif s.counter:
            phase = "Serangan balik"
        return f"{self.tracker.teams[s.owner]} · {phase}"

    def live_text(self):
        data = self.metrics()
        if not data:
            return "Menunggu pengamatan"
        quality = (f"60 d | Deteksi 4+ {data.get('deteksi_4_persen','-')}% | Dua tim "
                   f"{data.get('dua_tim_persen','-')}% | Valid {data['valid_persen']}% ({data['kualitas']}) | "
                   f"Arah {data.get('perubahan_arah',0)}×")
        if "intensitas" not in data:
            tempo = data["tempo_rata"]
            return f"{quality}\nTempo {tempo if tempo != '' else '-'} | {data['status_data']}"
        if data.get("jarak_tren_detik",60) > 60:
            data["tren"] += " (vs 120 d)"
        return ("60 d A/B: Gelombang {gelombang_a}/{gelombang_b} | Maju {rata_maju_a}/{rata_maju_b}"
                " | Est. telat {estimasi_telat_a}/{estimasi_telat_b}\n"
                "Ganti {pergantian_per_menit}/menit | Tempo {tempo_rata} | Intensitas {intensitas} | {tren}"
                ).format(**{k:v if v != "" else "-" for k,v in data.items()}) + "\n" + quality

    def summary(self, seconds):
        if not self.samples:
            return "Menunggu", 0, 0, 0
        data = self.metrics(seconds,trend=False)
        coverage = data["valid_detik"]
        if data["status_data"] != "Valid":
            state = "Mengisi" if data["status_data"]=="Mengisi" else "Data kurang"
            return state,0,0,coverage
        a,b = data["gelombang_a"],data["gelombang_b"]
        return data["status_bola"],a,b,coverage

    def territory_text(self):
        d = self.metrics(30,trend=False)
        if self.paused or "kiri_pct" not in d:
            return ""
        areas = (f"30 d kiri/tengah/kanan: {d['kiri_pct']:.0f}/{d['tengah_pct']:.0f}/{d['kanan_pct']:.0f}%"
                 f" | Cakupan {d['cakupan_wilayah_pct']:.0f}%")
        if "wilayah_a_pct" not in d:
            return areas
        scores = []
        for sec in (30,60,120):
            row = self.metrics(sec,trend=False)
            scores.append(f"{row['momentum_a']}/{row['momentum_b']}" if "momentum_a" in row else "-")
        return (areas+"\nMomentum A/B (30, 60, 120 d): "+" | ".join(scores)
                +f"\nBek terlihat A/B: {d.get('pertahanan_a','-')} / {d.get('pertahanan_b','-')}")

    def ball_text(self):
        d = self.metrics(30,trend=False)
        if self.paused:
            return f"Jeda: {self.paused} | Pengamatan taktis dihentikan sementara"
        if self.possession.our_direction:
            location = (f"Z{d['area_kita']} {d['lokasi_bola']}" if "area_kita" in d else "Lokasi belum terbaca")
        else:
            location = (f"Zona {d['zona']} | Posisi {d['posisi_pct']}%" if "zona" in d else
                    f"Dari kiri: Z{d['zona_kiri']} | {d['posisi_kiri_pct']}%" if "zona_kiri" in d else "Zona -")
        text = (f"Bola: {d.get('penguasa','-')} | {location} | Cakupan 30 d: bola {d.get('bola_pct',0):.0f}% "
                f"peta {d.get('peta_pct',0):.0f}% kontrol {d.get('penguasaan_valid_pct',0):.0f}%")
        if "area_kita" in d:
            text += (f"\n{d.get('situasi_area','Kontrol belum jelas')} | Jarak ke gawang (perkiraan): "
                     f"kita {d['jarak_gawang_kita_m']:.0f} m / lawan {d['jarak_gawang_lawan_m']:.0f} m")
        elif not self.possession.our_direction:
            text += "\nPilih Atur tim untuk membedakan kotak kita dan lawan."
        if "masuk_z3_a" in d:
            text += ("\nA/B: Kontrol {penguasaan_pct_a}/{penguasaan_pct_b}% | Z3 {masuk_z3_a}/{masuk_z3_b}"
                     " | Kotak {masuk_kotak_a}/{masuk_kotak_b} | Balik {serangan_balik_a}/{serangan_balik_b}"
                     "\nProgres {maju_m_a}/{maju_m_b} m | Waktu Z3 {waktu_z3_d_a}/{waktu_z3_d_b} d"
                     " | Tekanan {tekanan_d_a}/{tekanan_d_b} d").format(**d)
        return text

    def report(self):
        teams = self.tracker.teams
        m = self.current
        names = [f"{team} {'→' if self.tracker.direction==(-1)**i else '←'}"
                 for i,team in enumerate(teams)]
        line = "  |  ".join(names) or "Mengenali warna kaus..."
        if m:
            line = "  |  ".join(f"{name}  maju {m.forward[i]}  mundur {m.back[i]}  kejar {m.chase[i]}"
                               for i,name in enumerate(names))
            line += f"  |  Celah layar {m.gap/6.4:.0f}%"
        else:
            line += "  |  Data kurang"
        summaries = [self.summary(w) for w in self.windows]
        text = "   •   ".join(f"{w} d: {s[0]} ({s[1]}/{s[2]})" for w,s in zip(self.windows,summaries))
        values = (names or ["",""]) + ([*m.forward,*m.back,*m.chase,round(m.gap/6.4,1)] if m else [""]*7)
        for label,a,b,coverage in summaries:
            values.extend([label,a,b,round(coverage,1)])
        data = self.metrics(30,trend=False)
        status = (f"Level {data['level_analisis']} | {data['fokus_analisis']}"
                  if data and not self.paused else "Jeda" if self.paused else "Menunggu")
        extra = self.territory_text()
        if extra:
            extra = "\n"+extra+"\n"+data["kesimpulan"]
        if data and not self.paused:
            extra += (f"\nKontrol langsung {data.get('kontrol_langsung_pct',0):.0f}% | "
                      f"Operan A/B {data.get('operan_a','-')}/{data.get('operan_b','-')}")
        return line+"\n"+text+"\n"+self.live_text()+"\n"+status+" | "+self.ball_text()+extra,values

    @classmethod
    def columns(cls):
        return ["tim_a","tim_b","maju_a","maju_b","mundur_a","mundur_b","kejar_a","kejar_b",
                "celah_tengah_layar_pct"]+[f"{k}_{w}s" for w in cls.windows
                for k in ("pola_pemain","lari_a","lari_b","valid_detik")]
