"""Screen monitor layout. Pixel fonts keep controls legible at different DPI."""
from pathlib import Path
from datetime import datetime
from tkinter.scrolledtext import ScrolledText
from saba_rating import Ratings, alerts, leaders, history
from exchange import saba_text
import tkinter as tk
from defense_windows import METRICS, WINDOWS
import time

import cv2
import numpy as np
from goal_chance import fading_text, goalless_text, headline, late_text, prediction_text, signs_text, stalled_text, team_chances
from player_signals import signal_text, signals_text
from defense_tracker import attack_text
from peringatan import Warning as Advice, diagnose
from player_tracker import visible_motion
from chance_tracker import chance_text
from pace import pace_text
from support import support_text
from five_points import points_text
from situasi import Situation, openness_text, plain, read as read_situation
from big_chances import big_save_text
from player_form import GOOD, POOR, backs_list, comma, deeds_list, player_text, position_text, reasons
from shot_result import result_text
from attack_grade import attack_grade_text, quality_text
from keeper_grade import keeper_text
from defense_grade import grade_text
from weak_spots import goal_near, weak_detail
from official_stats import SHORT

CAMERA_FILE = Path(__file__).with_name("kamera_saba.txt")


def camera_choice(path):
    try:
        value = path.read_text(encoding="utf8").strip()
    except (OSError, UnicodeError):
        return "Auto"
    return value if value in ("16","15/20") else "Auto"


BG = "#101b2c"
CARD = "#1b2a40"
TEXT = "#f4f8ff"
MUTED = "#bac9dd"
MINT = "#5ce6bf"
GOLD = "#ffd180"
PENS = ((80, 245, 235), (255, 203, 74))


class StableLabel(tk.Label):
    def configure(self,cnf=None,**kwargs):
        if cnf is not None or not kwargs:
            return super().configure(cnf,**kwargs)
        previous = self.__dict__.setdefault("_shown",{})
        changes = {k:v for k,v in kwargs.items() if previous.get(k)!=v}
        if changes:
            super().configure(**changes)
            previous.update(changes)

    config = configure


def show_frame(widget,frame):
    h,w = frame.shape[:2]
    data = f"P6\n{w} {h}\n255\n".encode()+frame.tobytes()
    if getattr(widget,"_frame_size",None)!=(w,h):
        widget.image = tk.PhotoImage(master=widget,data=data,format="PPM")
        widget.configure(image=widget.image)
        widget._frame_size = w,h
    else:
        widget.image.configure(data=data,format="PPM")


def yolo_status(tracker,now):
    state = tracker.recovery
    device = tracker.body.device if tracker.body else ("terputus" if tracker.offline else "nonaktif")
    frames = [t for t in state.frames if 0<=now-t<=3]
    fps = "—"
    if len(frames)>1 and frames[-1]>frames[0] and now-frames[-1]<1:
        fps = f"{(len(frames)-1)/(frames[-1]-frames[0]):.1f}"
    return f"YOLO {device}  ·  {fps} FPS  ·  Pulih {state.recovered}×"


class BallOverlay:
    def __init__(self):
        self.point = self.sample = None

    def position(self,point,sample,measured=False):
        if point is None:
            self.point = self.sample = None
        elif measured:
            self.point,self.sample = point,sample
        elif self.sample!=sample:
            if (self.point is not None and 0<sample-self.sample<.35 and
                    sum((x-y)**2 for x,y in zip(point,self.point))<12**2):
                point = tuple(.7*x+.3*y for x,y in zip(point,self.point))
            self.point,self.sample = point,sample
        return self.point


def draw_defense(frame,defense,now):
    if defense.last is None or now-defense.last>.45:
        return
    h,w = frame.shape[:2]
    for team,top,bottom in defense.lines:
        def point(y):
            return round((top+(bottom-top)*(y-35)/300)*w/640),round(y*h/360)
        held = team in defense.estimated
        for y in range(35,330,20 if held else 16):
            cv2.line(frame,point(y),point(y+9),PENS[team],1 if held else 2,cv2.LINE_AA)
    for x,y in defense.marks:
        center = round(x*w/640),round(y*h/360)
        cv2.ellipse(frame,center,(12,6),0,0,360,(40,10,10),4,cv2.LINE_AA)
        cv2.ellipse(frame,center,(12,6),0,0,360,(255,69,69),2,cv2.LINE_AA)


def defense_text(defense,names,now):
    names = tuple(names)
    rows = []
    for kind,title in (("ball","Bola melewati garis bek"),("dribble","Bek dilewati (giring)"),("pass","Garis ditembus umpan"),
                       ("shot","Tembakan tembus pertahanan")):
        groups = []
        for i,name in enumerate(names):
            values = defense.counts(now,i,kind)
            possible = defense.indications(now,i,kind)
            numbers = [("—" if n is None else str(n))+(f" (+{m}?)" if m else "")
                       for n,m in zip(values,possible)]
            groups.append(name+" "+" / ".join(numbers))
        rows.append(title+" (30 d / 60 d)    "+"    |    ".join(groups))
    if any("?" in row for row in rows):
        rows[0] += "    +? indikasi"
    return "\n".join(rows)


LEGEND = """Kotak = pemain   ·   Panah = arah larinya   ·   TB = tanpa bola   ·   B = pegang bola
Garis hijau = kotak penalti   ·   Garis putus-putus = pertahanan   ·   Lingkaran merah = bek dilewati"""


def draw_penalty_players(frame,p,now):
    if p.last is None or now-p.last>.35 or p.paused:
        return
    height,width = frame.shape[:2]
    for i,x,y,role in p.boxes.marks:
        at = round(x*width/640),round(y*height/360)
        cv2.ellipse(frame,at,(11,4),0,0,360,PENS[i],2,cv2.LINE_AA)
        tag = {"tanpa_bola":"TB","pembawa":"B"}.get(role,"?")
        label_at = (min(width-20,at[0]+12),at[1])
        cv2.putText(frame,tag,label_at,cv2.FONT_HERSHEY_SIMPLEX,.42,(10,20,28),3,cv2.LINE_AA)
        cv2.putText(frame,tag,label_at,cv2.FONT_HERSHEY_SIMPLEX,.42,PENS[i],1,cv2.LINE_AA)


def draw_penalty(frame,patterns,now):
    body = patterns.tracker.body
    if not body or patterns.paused or patterns.last is None or now-patterns.last>.45:
        return
    box = body.pitch.outline
    if box is None:
        view = body.pitch.view
        if view is None or view.field_x not in (16.5,88.5):
            return
        # Do not keep drawing a box from lines that are no longer visible.
        seen = getattr(body.pitch,"seen",None)
        if seen is not None and now-seen>.6:
            return
        def project(u,v):
            y = view.row(v)
            return view.column(u,y),y
        front = view.field_x
        goal = 0 if front==16.5 else 105
        corners = [project(front,13.84),project(goal,13.84),project(goal,54.16),project(front,54.16)]
    else:
        corners = box.corners
    h,w = frame.shape[:2]
    points = [(round(x*w/640),round(y*h/360)) for x,y in corners]
    # Front and observed flank are solid. Extrapolated edges and brief
    # camera-following estimates are dashed.
    top = corners[3][1]>340
    for i,a in enumerate(points):
        b = points[(i+1)%4]
        ok,a,b = cv2.clipLine((0,0,w,h),a,b)
        if not ok:
            continue
        solid = box is not None and box.stamp==patterns.last and i in (3,0 if top else 2)
        color = (92,255,171) if solid else (255,209,101)
        if solid:
            cv2.line(frame,a,b,color,2,cv2.LINE_AA)
        else:
            length = max(1,int(((b[0]-a[0])**2+(b[1]-a[1])**2)**.5))
            def at(t):
                return tuple(round(x+(y-x)*t/length) for x,y in zip(a,b))
            for t in range(0,length,12):
                cv2.line(frame,at(t),at(min(length,t+6)),color,1,cv2.LINE_AA)


def draw_ball(frame, patterns, now, debug=False, overlay_state=None):
    body = patterns.tracker.body
    if patterns.paused or not body or patterns.last is None or now-patterns.last>.45:
        if overlay_state:
            overlay_state.position(None,None)
        return
    h,w = frame.shape[:2]
    def pixel(x,y):
        return round(x*w/640),round(y*h/360)
    view = body.pitch.view
    if view:
        overlay = frame.copy()
        for u in (35,70):
            cv2.line(overlay,pixel(view.column(u,44),44),pixel(view.column(u,318),318),(255,255,255),2)
        cv2.addWeighted(overlay,.36,frame,.64,0,frame)
    ball = body.ball
    if patterns.possession.our_direction and w>=260 and h>=120:
        direction = patterns.possession.our_direction
        left,right = ("KITA","LAWAN") if direction==1 else ("LAWAN","KITA")
        lo,hi,y = w//2-67,w//2+67,h-15
        cv2.rectangle(frame,(lo-48,y-11),(hi+48,y+10),(16,27,44),-1)
        cv2.line(frame,(lo,y),(hi,y),(169,185,202),2)
        for title,x in ((left,lo-43),(right,hi+6)):
            cv2.putText(frame,title,(x,y+4),cv2.FONT_HERSHEY_SIMPLEX,.37,(245,248,255),1,cv2.LINE_AA)
        if view and ball.measured:
            pos = view.ground(*ball.point)
            if pos:
                cv2.circle(frame,(round(lo+(hi-lo)*pos[0]/105),y),5,(255,225,60),-1)
    if debug:
        for x,y,score in ball.options:
            u,v = pixel(x,y)
            cv2.circle(frame,(u,v),4,(95,215,255),1)
            cv2.putText(frame,f"{score:.2f}",(u+5,v-6),cv2.FONT_HERSHEY_SIMPLEX,.36,(95,215,255),1,cv2.LINE_AA)
        for x,y,reason in ball.rejected[:6]:
            u,v = pixel(x,y)
            cv2.drawMarker(frame,(u,v),(255,80,80),cv2.MARKER_TILTED_CROSS,9,2)
            cv2.putText(frame,reason,(max(0,min(u+6,w-120)),max(12,v-6)),
                        cv2.FONT_HERSHEY_SIMPLEX,.37,(255,95,95),1,cv2.LINE_AA)
        state = "terukur" if ball.measured else "perkiraan" if ball.point else "mencari"
        cv2.putText(frame,f"Bola {state} | skor {ball.confidence:.2f}",(10,20),
                    cv2.FONT_HERSHEY_SIMPLEX,.47,(255,235,97),1,cv2.LINE_AA)
    trace = getattr(getattr(patterns,"entries",None),"trace",None)
    outline = getattr(body.pitch,"outline",None)
    if trace and outline and now-trace[0]<.8 and trace[1]==outline.side:
        inverse = cv2.invert(outline.matrix)[1]
        start,end = cv2.perspectiveTransform(np.float32([[trace[2],trace[3]]]),inverse)[0]
        cv2.arrowedLine(frame,pixel(*start),pixel(*end),(255,205,55),2,cv2.LINE_AA)
    # Never blend a current measurement with a previous prediction.
    point = ball.point
    if not ball.measured and (ball.seen is None or now-ball.seen>.15):
        point = None
    if overlay_state:
        point = overlay_state.position(point,patterns.last,ball.measured)
    if point is None:
        return
    color = (255,228,42) if ball.measured else (176,184,202)
    trail = list(ball.trail)
    for a,b in zip(trail,trail[1:]):
        cv2.line(frame,pixel(*a),pixel(*b),color,1,cv2.LINE_AA)
    cv2.circle(frame,pixel(*(ball.point if debug else point)),8,color,2,cv2.LINE_AA)
    if patterns.possession.carrier:
        cv2.ellipse(frame,pixel(*patterns.possession.carrier),(12,5),0,0,360,(76,255,151),2)


ALARM = 4.                  # seconds the card goes on blinking after the danger was last seen
FLASH,ALERT = .25,"#c62828"     # half a blink; two blinks a second, as faster ones can harm sensitive people


def lit(now,since):
    """Whether the blinking card is red at this moment; it starts red."""
    return int((now-since)/FLASH+1e-6)%2==0


def label(parent, text="", size=14, color=TEXT, bold=False, **kwargs):
    return StableLabel(parent, text=text, bg=parent["bg"], fg=color, bd=0,
                    font=("Segoe UI", -size, "bold" if bold else "normal"), **kwargs)


def button(parent, title, action):
    b = tk.Button(parent, text=title, command=action, bg="#2a405d", fg=TEXT,
                  activebackground="#385573", activeforeground=TEXT, relief="flat",
                  cursor="hand2", font=("Segoe UI", -13, "bold"), padx=9, pady=4, bd=0)
    b.pack(side="left", padx=(0, 6))
    return b


def place_monitor(root, area):
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    left, right = area["left"], area["left"] + area["width"]
    space = max(left, sw-right)
    width = min(760, max(550, space-48), sw-32)
    height = min(sh-104, 335+round(width*.5625))
    x = 14 if left >= sw-right else sw-width-16
    root.geometry(f"{width}x{height}+{x}+34")
    root.minsize(560, 560)
    return width,height


class CountDisplay:
    """Hold only the display, never feed estimates into match statistics."""
    def __init__(self):
        self.last = None

    def resolve(self, motion, source, now, active):
        if not active:
            self.last = None
            return None,False
        if motion is not None:
            self.last = source,now,motion
        elif self.last:
            key,stamp,value = self.last
            if key==source and 0<=now-stamp<=.55:
                return value,True
            self.last = None
        return motion,False


def form_text(standouts,names,short=False):
    """The players who do well and those who struggle, in two lines. short: without the reasons."""
    lines = []
    for word,which in (("PEMAIN BAGUS",0),("PEMAIN KURANG",1)):
        found = [f"{names[key]} {player_text(row,short)}" for key in "ab" for row in standouts[key][which][:1]]
        lines.append(f"{word}:  {'   |   '.join(found) or 'belum ada yang menonjol'}")
    return "\n".join(lines)


SQUAD = 16          # eleven and the substitutes a match can see

# Column titles of the table under the video: in full, and for a narrow window.
TITLES = {False:("Tim dan arah","Masuk kotak","Tembakan (tepat)","Interception","Bola hilang","Tangkap / tepis","Pojok"),
          True:("Tim dan arah","Kotak","Tembakan","Interception","Hilang","Kiper","Pojok")}


class Dashboard:
    def __init__(self, root, area, details):
        self.root, self.area = root, area
        self.mark = tk.BooleanVar(root, True)
        self.ball_overlay = BallOverlay()
        self.last_count = -1
        self.last_entry = "belum ada"
        self.form_at = float("-inf")
        self.rating_folder = None
        self.rating_form = None
        self.rating_state = Ratings()
        self.saba = tk.BooleanVar(root,False)
        self.count_source = None
        self.count_display = CountDisplay()
        self.situation = Situation()
        self.names = {}
        self.official = None            # what the game itself said, in the order of the names on the scoreboard
        self.board_names,self.order = ("",""),None
        root.configure(bg=BG)
        root.title("SABA  |  Monitor pertandingan")
        self.placed = place_monitor(root, area)      # size of the window as long as the user leaves it alone
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=16, pady=(10, 6))
        label(top, "SABA  ·  LIVE", 13, MINT, True).pack(side="left")
        self.engine = label(top,"",13,MUTED,anchor="w")
        self.engine.pack(side="left",padx=8)
        self.tempo = label(top, "Tempo —", 13, MUTED, True)
        self.tempo.pack(side="right")
        self.pace = label(top,pace_text({}),13,MUTED,True)
        self.pace.pack(side="right",padx=(0,12))
        score_row = tk.Frame(root,bg=BG)
        score_row.pack(fill="x",padx=16)
        self.yolo_status = label(score_row,"YOLO …",13,MUTED,anchor="e")
        self.yolo_status.pack(side="right")
        self.board = label(score_row,"Papan skor: menunggu pembacaan",15,MINT,True,anchor="w")
        self.board.pack(side="left",fill="x",expand=True)
        card = self.card = tk.Frame(root,bg=CARD)
        card.pack(fill="x",padx=16,pady=(6,6))
        self.now_title = label(card,"MEMBACA PERMAINAN",24,TEXT,True,anchor="w")
        self.now_title.pack(fill="x",padx=12,pady=(5,0))
        self.now_text = label(card,"Menunggu pemain terlihat di lapangan.",14,MUTED,anchor="w")
        self.now_text.pack(fill="x",padx=12)
        self.chance = label(card,"TITIK LEMAH:  belum cukup terbaca",14,MUTED,True,anchor="w",justify="left")
        self.chance.pack(fill="x",padx=12,pady=(0,6))
        self.advice = Advice()
        self.covered = False
        self.warning = label(root,"",13,GOLD,True,anchor="w",justify="left")
        self.next_goal = label(root,"",19,GOLD,True,anchor="w")
        self.head = label(root,"",15,TEXT,True,anchor="w",justify="left")
        self.next_goal.pack(fill="x",padx=16)
        self.head.pack(fill="x", padx=16)
        self.hint = label(root, "Laporan 15 detik pertama sedang dikumpulkan.", 13, MUTED, anchor="w",justify="left",height=2)
        self.hint.pack(fill="x", padx=16, pady=(1, 9))

        self.controls = tk.Frame(root, bg=BG)
        self.controls.pack(side="bottom", fill="x", padx=16, pady=(9, 12))
        tk.Checkbutton(self.controls, text="Penanda", variable=self.mark, bg=BG,
                       fg=TEXT, selectcolor=CARD, activebackground=BG, activeforeground=MINT,
                       font=("Segoe UI", -13), bd=0).pack(side="right")
        self.details = details
        self.debug_ball = tk.BooleanVar(root,False)
        self.performance = tk.Label(details,text="Mode ringan | Menunggu sampel")
        self.performance.pack()
        tk.Checkbutton(details,text="Debug bola: kandidat, skor dan penolakan (B)",variable=self.debug_ball).pack()
        root.bind("<KeyPress-b>",lambda _: self.debug_ball.set(not self.debug_ball.get()))
        periods = tk.Frame(details, bg=BG)
        periods.pack(side="bottom", fill="x", padx=13, pady=(10, 0))
        self.periods = []
        self.spans = (15,30,60,120)
        for i, sec in enumerate(self.spans):
            periods.columnconfigure(i, weight=1, uniform="time")
            cell = tk.Frame(periods, bg=CARD)
            cell.grid(row=0, column=i, sticky="ew", padx=3)
            label(cell, f"{sec} detik terakhir", 13, MUTED).pack(pady=(6,0))
            status = label(cell, "Menunggu", 15, TEXT, True)
            status.pack(pady=(0,7))
            self.periods.append(status)

        # The main window shows only the few numbers that matter; the rest is here.
        full = tk.Frame(details,bg=CARD)
        full.pack(side="bottom",fill="x",padx=16,pady=(10,0))
        self.full = label(full,"",13,TEXT,anchor="w",justify="left")
        self.full.config(wraplength=720)          # long reasons go on the next line
        self.full.pack(fill="x",padx=12,pady=6)
        self.stats = label(full,"",13,MUTED,anchor="w",justify="left")
        self.stats.pack(fill="x",padx=12,pady=(0,6))
        label(full,LEGEND,13,MUTED,anchor="w",justify="left").pack(fill="x",padx=12,pady=(0,6))

        self.note = label(root,"",13,MUTED,anchor="w")
        self.note.pack(side="bottom",fill="x",padx=16,pady=(5,0))
        self.form = label(root,"",13,TEXT,anchor="w",justify="left")
        self.form.pack(side="bottom",fill="x",padx=16,pady=(5,0))
        self.saba_notice = label(root,"",13,"#ff998a",True,anchor="w",justify="left")
        self.said = label(root,"",13,MINT,anchor="w",justify="left")
        table = tk.Frame(root, bg=CARD)
        table.pack(side="bottom", fill="x", padx=16, pady=(8,0))
        self.titles = []
        for i,title in enumerate(TITLES[False]):
            table.columnconfigure(i,weight=1)
            field = label(table,title,13,MUTED,anchor="center" if i else "w")
            field.grid(row=0,column=i,sticky="ew",padx=(12,0) if not i else 4,pady=(6,0))
            self.titles.append(field)
        table.bind("<Configure>",lambda event:self.fit_titles(event.width))
        self.rows = []
        for row,color in enumerate(("#50f5eb","#ffcb4a"),1):
            cells = []
            for j in range(len(self.titles)):
                field = label(table,"—",17,color if not j else TEXT,True,anchor="center" if j else "w")
                field.grid(row=row,column=j,sticky="ew",padx=(12,0) if not j else 0,pady=(0,5))
                cells.append(field)
            self.rows.append(cells)
        self.def_strip = tk.Frame(root,bg=CARD)
        self.def_strip.pack(side="bottom",fill="x",padx=16,pady=(4,0))
        self.def_lines = {}
        for seconds in WINDOWS:
            line = label(self.def_strip,f"Bek {seconds} d | Menunggu data",13,MUTED,True,anchor="w",justify="left")
            line.pack(fill="x",padx=8,pady=1)
            self.def_lines[seconds] = line
        self.moves = None
        self.list_panel = None          # the window with all players, once it was opened
        self.latest = {}        # the last report of 15 seconds
        self.reports = []       # the last few, the newest first
        self.preview = tk.Label(root, bg="#080f19", bd=0, highlightthickness=0)
        self.preview.pack(fill="both",expand=True,padx=16)
        self.blocked = False
        self.alarm = None               # when the danger of a goal began, when it was last seen, attacking team
        self.notice = ""
        self.last_update = -1
        self.compact = False

    def make_room(self):
        """Lengthen the window when more lines appear, or the video would shrink to a strip.

        Never beyond the screen, and not once the user has chosen a size.
        """
        root = self.root
        width,height = root.winfo_width(),root.winfo_height()
        if not root.winfo_viewable() or root.state()!="normal" or (width,height)!=self.placed:
            return
        lines = root.winfo_reqheight()-self.preview.winfo_reqheight()
        wanted = min(root.winfo_screenheight()-70-max(0,root.winfo_y()),lines+round((width-32)*.5625))
        if wanted>height:
            self.placed = width,wanted
            root.geometry(f"{width}x{wanted}")

    def fit_titles(self,width):
        """Shorter column titles in a narrow window."""
        for field,title in zip(self.titles,TITLES[width<700]):
            if field.cget("text")!=title:
                field.config(text=title)

    def attach(self, patterns, configure, swap, reset):
        self.patterns = patterns
        patterns.enable_body_tracking()
        button(self.controls,"Atur tim",configure)
        button(self.controls,"Balik babak",swap)
        button(self.controls,"Kenali ulang",reset)
        button(self.controls,"Detail",self.details.deiconify)
        button(self.controls,"Bek",self.show_defense)
        self.root.bind("<KeyPress-p>",lambda _:self.show_defense())
        button(self.controls,"Pemain",self.show_players)
        self.root.bind("<KeyPress-n>",lambda _:self.show_players())
        self.profile = tk.StringVar(self.root,camera_choice(CAMERA_FILE))
        def change_profile(value,save=True):
            if save:
                try:
                    CAMERA_FILE.write_text(value,encoding="utf8")
                except OSError as error:
                    print(f"Gagal menyimpan kamera: {error}",flush=True)
            self.patterns.tracker.recovery.profile = value
            body = self.patterns.tracker.body
            if body:
                body.pitch.profile = value
                body.pitch.wide = value=="16"
                body.pitch.track_until = -1.
                body.pitch.view = body.pitch.outline = None
                self.patterns.direction_changed = True
        change_profile(self.profile.get(),False)
        menu = tk.OptionMenu(self.controls,self.profile,"Auto","16","15/20",command=change_profile)
        menu.config(bg=CARD,fg=TEXT,highlightthickness=0,font=("Segoe UI",-13))
        menu.pack(side="left")
        for widget in self.controls.winfo_children():
            if isinstance(widget,tk.Button):
                widget.config(padx=3)
                widget.pack_configure(padx=(0,4))

    def overlaps(self):
        a = self.area
        for w in (self.root, *self.root.winfo_children()):
            if not isinstance(w,(tk.Tk,tk.Toplevel)) or not w.winfo_viewable():
                continue
            x,y = w.winfo_rootx(),w.winfo_rooty()
            if (x < a["left"]+a["width"] and x+w.winfo_width()>a["left"]
                and y-32 < a["top"]+a["height"] and y+w.winfo_height()>a["top"]):
                return True
        return False

    def show_report(self,history,seconds,minute=""):
        self.tempo.config(text=f"Laporan {seconds:02d} dtk")
        self.reports = list(history)
        latest = self.latest = history[0] if history else {}
        self.show_signal()
        self.pace.config(text=pace_text(latest),
                         fg={"CEPAT":MINT,"SEDANG":GOLD,"LAMBAT":"#ff8894"}.get(latest.get("tempo_laga"),MUTED))
        self.next_goal.config(text="" if self.blocked or not latest else headline(history) or "SINYAL GOL:  menunggu menit dan skor terbaca")
        if self.blocked:
            return
        if not history:
            self.stats.config(text="")
            self.hint.config(text="Laporan 15 detik pertama sedang dikumpulkan.")
            return
        row = history[0]
        unsure = "  (belum yakin)" if row["keyakinan"]=="RENDAH" else ""
        self.hint.config(text=f"15 DETIK TERAKHIR:  {plain(row['kesimpulan'])}{unsure}",
                         wraplength=max(490,self.root.winfo_width()-38))
        lines = []
        for r in list(history)[1:]:
            text = plain(r["kesimpulan"])
            lines.append(f"Laporan {r['waktu']}   {text if len(text)<=72 else text[:70]+'…'}")
        if minute:
            lines.insert(0,"Ringkasan 1 menit:  "+minute.split("\n")[-1].split(" | ")[0])
        if prediction_text(row.get("menit")):
            lines.insert(0,prediction_text(row["menit"]))
        if stalled_text(history):
            lines.insert(0,stalled_text(history))
        if fading_text(row):
            lines.insert(0,fading_text(row))
        if goalless_text(row):
            lines.insert(0,goalless_text(row))
        if late_text(history):
            lines.insert(0,late_text(history))
        self.stats.config(text="\n".join(lines))

    def refresh(self, tempo, now):
        p = self.patterns
        body = p.tracker.body
        samples = p.performance
        if self.details.winfo_viewable() and len(samples)>1:
            span = samples[-1][0]-samples[0][0]
            ms = sum(s[1] for s in samples)/len(samples)
            frames = list(p.video_frames)
            elapsed = frames[-1][0]-frames[0][0] if frames else 0
            changed = sum(active for _,active in frames[1:])/elapsed if elapsed>0 else 0
            extra = max(0,samples[-1][2]-samples[0][2])/span
            method = body.ball.method if body else "Tanpa YOLO"
            self.performance.config(text=f"{body.device if body else 'Warna'} | Pelacakan {ms:.0f} ms | {(len(samples)-1)/span:.1f} FPS"
                                         f" | Gambar aktif {changed:.1f} FPS | YOLO tambahan {extra:.1f}/d | Bola: {method}")
        self.yolo_status.config(text=yolo_status(p.tracker,now),
                                fg="#ff7777" if p.tracker.offline else MUTED)
        span = p.samples[-1][0]-p.samples[0][0] if p.samples else 0
        compact = self.root.winfo_height() < 860
        if compact != self.compact:
            self.compact = compact
            self.controls.pack_configure(pady=(6,6) if compact else (9,12))
            self.hint.pack_configure(pady=(0,3) if compact else (1,9))
            self.root.update_idletasks()
        if not self.blocked:
            main = p.openness(60)
            state = main["keterbukaan"]
            color = {"Terbuka":MINT,"Sedang":GOLD,"Tertutup":"#ff8894"}.get(state,TEXT)
            text = "\n".join(filter(None,(openness_text(main,span,self.names),
                                          saba_text(p,main,self.names),points_text(main,self.names))))
            self.head.config(text=text,fg=color,
                             wraplength=max(490,self.root.winfo_width()-38))
        self.sync_play(now)
        self.warn(now)
        if not self.details.winfo_viewable():
            return
        for sec,cell in zip(self.spans,self.periods):
            reading = p.openness(sec)
            state = reading["keterbukaan"]
            color = {"Terbuka":MINT,"Sedang":GOLD,"Tertutup":"#ff7780"}.get(state,TEXT)
            if reading["skor_keterbukaan"]!="":
                state += f" {reading['skor_keterbukaan']}"
            if state in ("Mengisi","Menunggu"):
                state = f"{int(span)} / {sec} detik"
                color = MUTED
            elif state=="Data kurang":
                state,color = "Data kurang",MUTED
            cell.config(text="Jeda" if p.paused else state,fg=color)

    def sync_play(self,now):
        """Update the ball state and headline together with every preview frame."""
        p = self.patterns
        engine = self.ball_line()
        compact,strength = self.compact,""
        if not self.blocked:
            sample = p.possession.history[-1] if p.possession.history else None
            evidence = (engine, sample.owner if sample else -1)
            changed = evidence!=getattr(self,"play_evidence",None)
            self.play_evidence = evidence
            now_reading = self.situation.update(read_situation(p,now,self.names),now,immediate=changed)
            text,strength = chance_text(p,[self.named(t) for t in p.tracker.teams or ("Tim A","Tim B")],now,reading=now_reading)
            self.chance.config(text=text,fg={"SINYAL":BG,"TINGGI":MINT,"SEDANG":GOLD,"RENDAH":TEXT}.get(strength,MUTED),
                               bg=GOLD if strength=="SINYAL" else CARD,       # a signal has to stand out
                               wraplength=max(470,self.root.winfo_width()-60))
            tint = {"serang":MINT,"mungkin":GOLD,"bangun":TEXT}.get(now_reading.level,MUTED)
            self.now_title.config(text=now_reading.title,fg=tint,
                                  font=("Segoe UI",-19 if compact or len(now_reading.title)>32 else -24,"bold"))
            self.now_text.config(text=now_reading.detail+("  "+self.notice if self.notice and p.paused!="Turun minum" else ""),
                                 wraplength=max(470,self.root.winfo_width()-60))
        if p.tracker.body:
            camera = p.tracker.body.pitch
            engine = "Kamera "+("16" if camera.wide else "15/20")+" · "+engine
        if p.tracker.offline:
            engine = "YOLO terputus"
            self.chance.config(text="TITIK LEMAH dijeda selama pemulihan YOLO",fg="#ff7777",bg=CARD)
        if p.paused=="Gambar diam" and not p.tracker.offline:
            engine = "Video diam | Analisis dijeda"
            self.yolo_status.config(text="YOLO dijeda | FPS --")
        self.engine.config(text=engine,fg="#ff7777" if p.tracker.offline else MUTED)
        self.blink(now,strength=="SINYAL" and "!" in text)       # the other signals are about a weakness, not about now

    def blink(self,now,signal):
        """Flash the whole card while a goal may be coming, and say for whom."""
        p = self.patterns
        near = goal_near(p.weak,now) if signal else None
        if near:
            began = self.alarm[0] if self.alarm and self.alarm[2]==near[1] else now
            self.alarm = began,now,near[1]
        owner = p.possession.history[-1].owner if p.possession.history else -1
        # Seen on the ball for a moment is enough; or it would start again each time that reading fails.
        if self.alarm and any(team in (0,1) and team!=self.alarm[2] for team in (owner,p.weak.keeps(now))):
            self.alarm = None
        if self.alarm and (self.blocked or p.paused or p.tracker.offline or not 0<=now-self.alarm[1]<=ALARM):
            self.alarm = None
        red = self.alarm is not None and lit(now,self.alarm[0])
        self.paint(red)
        if self.alarm:
            team = self.named((p.tracker.teams or ("Tim A","Tim B"))[self.alarm[2]])
            self.now_title.config(text=f"BAHAYA!  {team} MENGANCAM",fg="#ffffff" if red else GOLD,font=("Segoe UI",-24,"bold"))

    def paint(self,red):
        for field in (self.card,self.now_title,self.now_text):
            field.config(bg=ALERT if red else CARD)
        self.now_text.config(fg="#ffffff" if red else MUTED)
        if self.alarm:
            self.now_text.config(text="Kira-kira 1 dari 10 ancaman seperti ini jadi gol.")      # 4 of 38 in the logs

    def ball_line(self):
        p = self.patterns
        if p.paused or not p.tracker.body:
            return "Jeda" if p.paused else "Bola tidak dibaca"
        ball = p.tracker.body.ball
        if len(set(p.tracker.teams))!=2:
            return ("Bola terlihat" if ball.measured else "Mencari bola")+" · Memeriksa seragam"
        if ball.measured:
            sample = p.possession.history[-1] if p.possession.history else None
            if sample and sample.seen and sample.time==p.last and len(p.tracker.teams)==2:
                if sample.owner>=0:
                    return "Kontrol "+self.named(p.tracker.teams[sample.owner])
                if sample.screen_owner>=0:
                    return "Perkiraan kontrol "+self.named(p.tracker.teams[sample.screen_owner])
                if sample.reason in ("Diperebutkan","Bola bebas"):
                    return sample.reason
                if ball.confidence>=.8 and (not sample.mapped or sample.pending_team>=0):
                    near = p.ball_touch()
                    if near is not None:
                        return "Bola dekat "+self.named(p.tracker.teams[near])+" (belum pasti)"
            return "Bola terlihat"
        if ball.point is not None and (ball.seen is not None and p.last is not None and p.last-ball.seen<=.15):
            return "Bola perkiraan" if ball.method=="Prediksi" else "Kandidat bola"
        return "Bola tidak terlihat"

    def warn(self,now):
        """The advice line only takes space while there is something to say."""
        tracker = self.patterns.tracker
        if tracker.offline:
            remaining = max(0,int(tracker.recovery.retry_at-now+.999))
            status = f"Coba lagi dalam {remaining} detik" if remaining else "Coba lagi saat video aktif"
            text = f"Pelacakan bola terhenti. {status}. Statistik sebelumnya tersimpan."
        elif self.patterns.paused=="Turun minum":
            self.advice = Advice()
            text = ""
        else:
            text = self.advice.update(diagnose(self.patterns,now,self.covered,self.area["width"]),now)
        self.warning.config(fg="#ff7777" if tracker.offline else GOLD)
        if ("⚠  "+text if text else "")!=self.warning.cget("text"):
            self.warning.config(text="⚠  "+text if text else "",wraplength=max(490,self.root.winfo_width()-38))
            if text:
                self.warning.pack(fill="x",padx=16,pady=(0,4),before=self.head)
            else:
                self.warning.pack_forget()

    def show_problem(self,title,text):
        self.alarm = None
        self.paint(False)
        self.now_title.config(text=title,fg=GOLD,font=("Segoe UI",-24,"bold"))
        self.now_text.config(text=text,wraplength=max(470,self.root.winfo_width()-60))
        self.situation = Situation()

    def named(self,team):
        code = self.names.get(team)
        return code if code else team

    def official_counts(self):
        """The game's own numbers for teams a and b with what was seen since; only those it has shown."""
        p,known = self.patterns,self.official
        if not known or not self.order:
            return {}
        # A corner is noticed some seconds after it was given.
        found = {name:known.counted(name,self.order,events,late) for name,events,late in
                 (("tembakan",p.shots.done,1.),("tepat",p.aimed(),1.),("pojok",p.corners.done,8.))}
        return {name:value for name,value in found.items() if value}

    def show_official(self):
        """This line only takes space once the game has shown something."""
        text = self.official.text(self.board_names,words=SHORT,when="{}'") if self.official else ""
        if text!=self.said.cget("text"):
            self.said.config(text=text)
            if text:
                self.said.pack(side="bottom",fill="x",padx=16,pady=(5,0),after=self.form)
            else:
                self.said.pack_forget()
        self.said.config(wraplength=max(490,self.root.winfo_width()-38))

    def show_defense(self):
        if getattr(self,"def_panel",None) is None:
            panel = self.def_panel = tk.Toplevel(self.root,bg=BG)
            panel.title("Pertahanan kedua tim")
            panel.protocol("WM_DELETE_WINDOW",panel.withdraw)
            grid = tk.Frame(panel,bg=CARD,padx=15,pady=12)
            grid.pack(padx=16,pady=(16,8))
            label(grid,"Tim yang bertahan",16,TEXT,True).grid(row=0,column=0,sticky="w")
            self.def_names,self.def_cells = [],{}
            for i in range(2):
                name = label(grid,"",15,MINT,True)
                name.grid(row=0,column=1+i*2,columnspan=2)
                self.def_names.append(name)
                for j,seconds in enumerate(WINDOWS):
                    col = 1+i*2+j
                    label(grid,f"{seconds} d",13,MUTED,width=7).grid(row=1,column=col)
                    cells = self.def_cells[i,seconds] = []
                    for row,(_,title) in enumerate(METRICS,2):
                        if col==1:
                            label(grid,title,14).grid(row=row,column=0,sticky="w",padx=(0,12))
                        cell = label(grid,"",17,TEXT,True)
                        cell.grid(row=row,column=col,pady=5)
                        cells.append(cell)
            label(panel,"Satu hitungan per indikator per serangan. Jangan jumlahkan baris.",13,MUTED).pack()
            self.def_verdict = label(panel,"",13,TEXT,True,justify="left",wraplength=460)
            self.def_verdict.pack(pady=(6,0))
            self.def_note = label(panel,"",13,GOLD)
            self.def_note.pack(pady=(4,12))
            self.place_panel(panel)
        self.def_panel.deiconify()
        self.def_panel.lift()
        self.update_defense(time.monotonic())

    def place_panel(self,panel):
        """Keep a panel on the monitor side of the capture area."""
        panel.update_idletasks()
        width,height = panel.winfo_reqwidth(),panel.winfo_reqheight()
        x = max(0,min(self.root.winfo_rootx(),panel.winfo_screenwidth()-width-12))
        y = max(32,min(self.root.winfo_rooty()+50,panel.winfo_screenheight()-height-60))
        area = self.area
        if x+width>area["left"] and x<area["left"]+area["width"]:
            if area["left"]>=width+16:
                x = area["left"]-width-16
            elif area["left"]+area["width"]+width+16<=panel.winfo_screenwidth():
                x = area["left"]+area["width"]+8
        panel.geometry(f"+{x}+{y}")

    def show_players(self):
        """Everybody whose name came up, with his mark."""
        if self.list_panel is None:
            panel = self.list_panel = tk.Toplevel(self.root,bg=BG)
            panel.title("Pemain dan nilainya")
            panel.protocol("WM_DELETE_WINDOW",panel.withdraw)
            tools = tk.Frame(panel,bg=BG)
            tools.pack(fill="x",padx=12,pady=4)
            tk.Checkbutton(tools,text="Laga ini dari SABA · rating dan pola live",
                           variable=self.saba,command=self.toggle_saba,bg=BG,fg=TEXT,
                           selectcolor=CARD,activebackground=BG,activeforeground=MINT).pack(side="left")
            button(tools,"Riwayat SABA",self.show_rating_history)
            # Both lines keep their place while empty, so the list does not jump.
            self.list_signal = label(panel,"",22,GOLD,True,anchor="w")
            self.list_signal.pack(fill="x",padx=12,pady=(6,0))
            self.list_signs = label(panel,"",13,TEXT,anchor="w")
            self.list_signs.pack(fill="x",padx=12)
            grid = tk.Frame(panel,bg=CARD,padx=12,pady=8)
            grid.pack(padx=12,pady=(6,6))
            self.list_names,self.list_cells = [],[]
            for i,color in enumerate(("#50f5eb","#ffcb4a")):
                side = tk.Frame(grid,bg=CARD)
                side.grid(row=0,column=i,sticky="n",padx=(0,14) if not i else 0)
                name = label(side,"",16,color,True,anchor="w")
                name.grid(row=0,column=0,columnspan=5,sticky="w",pady=(0,3))
                self.list_names.append(name)
                rows = []
                for row in range(1,SQUAD+1):
                    # Fixed widths: the window must not jump while names come and go.
                    cells = [label(side,"",13,TEXT,True,anchor="w",width=19),label(side,"",12,MUTED,anchor="w",width=4),label(side,"",15,TEXT,True,anchor="e",width=4),
                             label(side,"",12,MUTED,anchor="w",width=33),label(side,"",13,TEXT,True,anchor="w",width=18)]
                    for column,cell in zip((0,1,2,4,3),cells):
                        cell.grid(row=row,column=column,sticky="w",padx=(0,8))
                    cells[1].config(cursor="hand2")
                    cells[1].bind("<Button-1>",lambda _,cell=cells[1]:self.move_player(cell))
                    rows.append(cells)
                self.list_cells.append(rows)
            self.list_note = label(panel,"",13,MUTED,justify="left",wraplength=700)
            self.list_note.pack(padx=12,pady=(0,10))
            self.place_panel(panel)
        self.list_panel.deiconify()
        self.list_panel.lift()
        self.update_players()

    def toggle_saba(self):
        p = self.patterns
        self.rating_form = p.form
        p.form.saba_active = self.saba.get()
        # A new tracker also invalidates outstanding background results.
        from saba_rating import BlockTracker
        p.saba_blocks = BlockTracker()
        self.rating_state = Ratings()
        if p.form.saba_active and not p.form.saba_id:
            p.form.saba_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.form_at = float("-inf")
        self.update_numbers(time.monotonic())

    def show_rating_history(self):
        window = tk.Toplevel(self.root)
        window.title("Riwayat SABA · perubahan dari laga sebelumnya")
        box = ScrolledText(window,width=82,height=28,bg=CARD,fg=TEXT,padx=14,pady=14)
        box.pack(fill="both",expand=True)
        box.insert("end",history(self.rating_folder))
        box.config(state="disabled")

    def move_player(self,cell):
        """A click on somebody's position changes it for this match."""
        i = self.list_index.get(cell)
        if i is not None and i<len(self.patterns.form.players):
            self.patterns.form.move(i)
            self.update_players()

    def show_signal(self):
        """The goal signal above the list of players, which is the window that stays open."""
        if self.list_panel is None:
            return
        rows = [] if self.blocked else self.reports
        text = headline(rows)
        self.list_signal.config(text=text or "SINYAL GOL:  menunggu menit dan skor terbaca",fg=MINT if "TERPENUHI" in text else GOLD)
        self.list_signs.config(text=signs_text(rows))

    def update_players(self):
        self.show_signal()
        p = self.patterns
        self.list_index = {}
        everybody = p.form.roster(p.results.results)
        signs = p.signals(team_chances(self.latest))
        now_up = {i for i in p.form.shown if i is not None}
        for i,team in enumerate(p.tracker.teams or ("Tim A","Tim B")):
            mine = [r for r in everybody if r["team"]=="ab"[i]]
            marks = [r["mark"] for r in mine if r["mark"] is not None]
            self.list_names[i].config(text=self.named(team)+(f"   rata-rata {comma(sum(marks)/len(marks))}" if marks else ""))
            for k,cells in enumerate(self.list_cells[i]):
                r = mine[k] if k<len(mine) else None
                if r is None:
                    texts,colors = ("",)*5,(TEXT,MUTED,TEXT,MUTED,TEXT)
                else:
                    mark,sign = r["mark"],signs[r["index"]]
                    self.list_index[cells[1]] = r["index"]
                    texts = (f"{'▸' if r['index'] in now_up else ' '} {r['number']} {r['name']}",position_text(r) or "(–)",
                             "—" if mark is None else comma(mark),
                             "baru sebentar terlihat" if mark is None else reasons(r["did"]) or "belum menonjol",
                             signal_text(sign))
                    colors = (TEXT,MUTED,MUTED if mark is None else MINT if mark>=GOOD else "#ff8894" if mark<=POOR else TEXT,MUTED,
                              "#ff8894" if sign["wrong"] else GOLD if sign["top"] else MINT if sign["change"]>0 else MUTED)
                for cell,text,color in zip(cells,texts,colors):
                    cell.config(text=text,fg=color)
        self.list_note.config(text="Nama pemain belum terbaca. Daftar terisi saat pemain memegang bola." if not everybody else
                              "▸ namanya sedang tampil di layar  ·  (K) kiper  (b) belakang  (t) tengah  (d) depan  ·  ? = perkiraan  ·  — belum cukup terlihat\n"
                              "GOL = peluang dia mencetak gol sampai akhir laga, kuning 3 teratas di timnya  ·  SALAH dan NAIK/TURUN dihitung dari 15 menit terakhir  ·  TAHAN = tembakan yang diselamatkan\n"
                              "Posisi keliru? Klik tandanya untuk menggantinya di laga ini.  Nilai dari 3 sampai 10, mulai dari 6. Ini perkiraan aplikasi, bukan nilai resmi gim.")

    def defense_line(self,now,seconds):
        p = self.patterns
        if p.paused or p.tracker.offline or self.blocked:
            return f"Bek {seconds} d | Analisis dijeda"
        teams = p.tracker.teams or ("Tim A","Tim B")
        parts = []
        for i,name in enumerate(teams):
            verdict = p.exposures.verdict(now,seconds,i)
            level = p.exposures.confidence(now,seconds,i)
            detail = f" (keyakinan {level})" if level!="-" else ""
            parts.append(f"{self.named(name)} {verdict}{detail}")
        return f"Bek {seconds} d | "+"  |  ".join(parts)

    def update_defense(self,now):
        p = self.patterns
        for i,t in enumerate(p.tracker.teams or ("Tim A","Tim B")):
            self.def_names[i].config(text=self.named(t))
        for (side,seconds),cells in self.def_cells.items():
            counts = p.exposures.counts(now,seconds,side)
            for j,cell in enumerate(cells):
                value = counts[j] if counts else None
                cell.config(text=str(value) if value is not None else "—",fg=GOLD if value else MUTED)
        lines = [self.defense_line(now,s) for s in WINDOWS]
        self.def_verdict.config(text="\n".join(lines),fg=GOLD if any("MUDAH" in line for line in lines) else TEXT)
        self.def_note.config(text=p.paused or "Jendela waktu video berjalan. Garis berarti data belum cukup.")

    def update_numbers(self,now):
        for seconds,line in self.def_lines.items():
            summary = self.defense_line(now,seconds)
            color = "#ff8585" if "MUDAH DITEMBUS" in summary else GOLD if "Ada celah" in summary else TEXT
            line.config(text=summary,fg=color,wraplength=max(460,self.root.winfo_width()-54))
        if getattr(self,"def_panel",None) and self.def_panel.winfo_viewable():
            self.update_defense(now)
        """The table under the video, and every other number in the detail window."""
        p = self.patterns
        entries,shots = p.entries.stats(now),p.shots.stats(now)
        names = {key:self.named(team) for key,team in zip(("a","b"),p.tracker.teams or ("Tim A","Tim B"))}
        minute = p.boxes.stats(60,now)

        def entered(key,window,span):
            """A dash, not zero, while nothing could be seen for that team."""
            sides = "ab" if key=="total" else key
            count = sum(entries[f"bola_masuk_serangan_{side}_{window}"] for side in sides)
            known = any(t is not None and 0<=now-t<span for t in map(p.entries.observed.get,sides))
            return str(count) if count or known else "—"

        def value(field,key,window=minute):
            number = window[field+"_"+key]
            return "—" if number=="" else str(number)

        def free(key):
            tb,least = value("tanpa_bola_di_kotak",key),value("minimal_tanpa_bola",key)
            if least!=tb:
                return "≥"+least
            if tb=="0" and value("di_kotak",key)=="1" and any(
                    role=="tidak_pasti" and team==int(key=="b") for team,_,_,role in p.boxes.marks):
                return "?"
            return tb

        windows = ("30s",30),("60s",60),("laga",float("inf"))
        found = p.results.stats(now,p.shots.done)
        reached,corners,cuts = p.reached(now),p.corners.stats(now),p.cuts.stats(now)
        lost = p.cuts.losses(now)
        real = self.official_counts()
        self.show_official()
        for key,cells in zip("ab",self.rows):
            through,tried = reached[key]
            saved = [found[f"tembakan_{kind}_{'b' if key=='a' else 'a'}_laga"] for kind in ("ditangkap","ditepis")]
            tries,aimed,kicks = (real[name][key] if name in real else own for name,own in
                                 (("tembakan",shots[f"tembakan_{key}_laga"]),("tepat",found[f"tembakan_tepat_{key}_laga"]),
                                  ("pojok",corners[f"pojok_{key}_laga"])))
            tries,aimed = (tries,min(tries,aimed)) if "tembakan" in real else (max(tries,aimed),aimed)
            texts = (f"{through} dari {tried}" if tried else entered(key,*windows[-1]),
                     f"{tries} ({aimed})" if tries else "0",
                     str(cuts[f"potong_operan_{key}_laga"]),str(lost[f"hilang_bola_{key}_laga"]),
                     " / ".join(map(str,saved)),str(kicks))
            for cell,text in zip(cells[1:],texts):
                cell.config(text=text)
        if self.rating_form is not p.form:
            self.rating_form = p.form
            self.saba.set(False)
            self.rating_state = Ratings()
            self.form_at = float("-inf")
        if now-self.form_at>=(.5 if p.form.saba_active else 2) or now<self.form_at:
            self.form_at = now
            if self.list_panel is not None and self.list_panel.winfo_viewable():
                self.update_players()
            columns,_,guard = p.quality_report(now)
            quality = quality_text(columns,names.values())
            notice = ""
            if p.form.saba_active:
                rows = p.form.roster(p.results.results)
                latest = self.rating_state.update(rows,names)
                if not (self.blocked or p.paused or p.tracker.offline):
                    notice = alerts(p,now,names,columns,guard)
                if self.order and all(self.board_names) and len(set(names.values()))==2 and self.names:
                    try:
                        self.rating_state.save(self.rating_folder,p.form.saba_id,rows,names)
                    except OSError:
                        notice += "  Riwayat SABA gagal disimpan"
                elif self.rating_folder:
                    latest = latest or "Riwayat menunggu nama dan urutan tim"
                quality = "\n".join(filter(None,(leaders(rows,names),latest,quality)))
            if notice:
                self.saba_notice.config(text=notice,wraplength=max(490,self.root.winfo_width()-38))
                if not self.saba_notice.winfo_manager():
                    self.saba_notice.pack(side="bottom",fill="x",padx=16,after=self.form)
            else:
                self.saba_notice.pack_forget()
            quality = quality.replace("PERTAHANAN:", "PERTAHANAN LAGA:")
            joined = support_text(p.support.stats(now),names.values())
            often = p.deeds_text(names.values())
            squads = "\n".join(filter(None,(signals_text(p.signals(team_chances(self.latest)),names),p.squads_text(names.values()))))
            self.form.config(text=(squads+"\n" if squads else "")+(quality+"\n" if quality else "")+form_text(p.standouts(),names,self.root.winfo_width()<660)+(often and "\n"+often)+(joined and "\n"+joined),wraplength=max(490,self.root.winfo_width()-38))
            self.root.update_idletasks()
            self.make_room()
        last = "belum ada"
        if p.entries.events:
            stamp,team = p.entries.events[-1]
            kind = p.entries.origin(stamp,team,now)
            who = names["b" if team=="a" else "a"] if kind=="sendiri" else names[team]
            text = {"serangan":"serangan","sendiri":"di kotak sendiri, bukan serangan","tak_pasti":"belum pasti serangan"}[kind]
            last = f"{who}, {max(0,int(now-stamp))} detik lalu ({text})"
        self.last_entry = last
        if not self.details.winfo_viewable():
            return
        if p.entries.waiting:
            last += f"  ·  {len(p.entries.waiting)} menunggu arah serangan"
        totals = {**p.attacks.stats(now),**shots,**p.headers.stats(now),**p.mistakes.stats(now)}
        attacks = attack_text(totals,names.values())
        attacks += "\n"+"\n".join(f"Hasil tembakan {name}:  {result_text(found,key)}" for key,name in names.items())
        attacks += "\nInterception, operan lawan yang dipotong (hanya yang terlihat jelas):  "+",  ".join(
            f"{name} {cuts[f'potong_operan_{key}_laga']}" for key,name in names.items())
        stops = p.duels.stats(now)
        attacks += "\nPenyerang lawan dimatikan bek (hanya yang terlihat jelas):  "+",  ".join(
            f"{name} {stops[f'bek_mematikan_{key}_laga']}" for key,name in names.items())
        attacks += "\nBek dilewati penyerang yang ia hadang:  "+",  ".join(
            f"{name} {stops[f'bek_dilewati_{key}_laga']}" for key,name in names.items())
        marks = p.form.marks(p.results.results)
        for key,name in names.items():
            rows = [player_text(r) for r in marks if r[1]==key]
            attacks += f"\nNilai pemain {name} (perkiraan):  {', '.join(rows) or 'belum cukup terlihat'}"
        did = p.form.actions(p.results.results)
        for title,what in (("Tembakan","tembakan"),("Operannya dipotong lawan","dipotong"),("Memotong operan lawan","memotong"),("Mematikan penyerang","mematikan"),("Gagal memotong operan","gagal"),("Dilewati penyerang","dilewati"),("Melewati lawan","melewati")):
            attacks += f"\n{title} per pemain:  "+"   |   ".join(f"{name}: {deeds_list(did,key,what) or '—'}" for key,name in names.items())
        backs = p.form.backs()
        for title,up in (("Bek ikut naik (perkiraan)",True),("Bek belum terlihat naik",False)):
            attacks += f"\n{title}:  "+"   |   ".join(f"{name}: {backs_list(backs,key,up) or '—'}" for key,name in names.items())
        groups = [name+"  "+" / ".join(entered(key,*w) for w in windows)
                  for key,name in (*names.items(),("total","Gabungan"))]
        origin = "Kotak sendiri (total)  "+", ".join(
            f"{name} {entries[f'bola_masuk_sendiri_{key}_laga']}" for key,name in names.items())
        if entries["bola_masuk_tak_pasti_a_laga"]+entries["bola_masuk_tak_pasti_b_laga"]:
            origin += "  ·  Belum pasti  "+", ".join(
                name+" "+"/".join(str(entries[f"bola_masuk_tak_pasti_{key}_{w}"])
                                  for w in ("30s","60s","laga"))
                for key,name in names.items())
        balls = "BOLA MASUK TERKONFIRMASI  (30 detik / 1 menit / total)\n"+"     |     ".join(groups)+"\nTerakhir: "+last+"\n"+origin
        short = p.boxes.stats(30,now)
        inside,moved,alone = [],[],[]
        for key,name in names.items():
            inside.append(name+(" belum terlihat" if value("di_kotak",key)=="—" else
                                f" {value('di_kotak',key)} ({free(key)} tanpa bola, {value('bek_lawan',key)} bek)"))
            moved.append(f"{name} {value('pemain_masuk',key,short)} / {value('pemain_masuk',key)}")
            alone.append(f"{name} {value('masuk_tanpa_bola',key,short)} / {value('masuk_tanpa_bola',key)}")
        unsure = [value("masuk_tidak_pasti",key) for key in names]
        players = ("Pemain di kotak lawan sekarang:  "+"   |   ".join(inside)
                   +"\nPemain masuk kotak (30 detik / 1 menit):  "+"   |   ".join(moved)
                   +"\nMasuk tanpa bola (30 detik / 1 menit):  "+"   |   ".join(alone)
                   +("   ·   belum pasti "+" dan ".join(unsure) if any(u not in ("0","—") for u in unsure) else ""))
        m,estimated = self.moves or (None,False)
        runs = "Lari maju / mundur / mengejar:  "+"   |   ".join(
            name+" "+(("~" if estimated else "")+" / ".join(str(getattr(m,k)[i]) for k in ("forward","back","chase"))
                      if m else "—") for i,name in enumerate(names.values()))
        columns,push,guard = p.quality_report(now)
        grades = "\n".join((*map(weak_detail,names.values(),p.weak.judge(p,now)),
                            *(attack_grade_text(name,found,columns[f"pola_serangan_{key}"])
                              for (key,name),found in zip(names.items(),push)),
                            *(grade_text(name,found,columns[f"ditembus_dari_{key}"])
                              for (key,name),found in zip(names.items(),guard)),
                            *map(keeper_text,names.values(),p.keeper_report(now)),
                            *(f"Pola {name}: "+(f"gol dari {columns[f'pola_gol_{key}']}  ·  " if columns[f"pola_gol_{key}"] else "")
                              +f"tembakan dari {columns[f'pola_tembakan_{key}']}"
                              for key,name in names.items() if columns[f"pola_tembakan_{key}"])))
        said = self.official.text(self.board_names) if self.official else ""
        self.full.config(text=(said+"\n\n" if said else "")+"\n\n".join((grades,attacks+"\n"+defense_text(p.defense,names.values(),now),
                                           players+"\n"+runs,balls)))

    def team_title(self,i):
        team = self.patterns.tracker.teams[i]
        code = self.names.get(team)
        return f"{team} ({code})" if code else team

    def update_counts(self, m, estimated=False):
        p = self.patterns
        mode = p.tracker.orientation
        uncertain = mode.conflict and not mode.manual
        self.moves = None if uncertain or not m else (m,estimated)
        for i,cells in enumerate(self.rows):
            name = f"Tim {i+1}"
            if p.tracker.teams:
                arrow = "→" if p.tracker.direction==(-1)**i else "←"
                if uncertain:
                    arrow = "?"
                if p.possession.our_direction:
                    name = f"{'Kita' if i==0 else 'Lawan'}: {self.team_title(i)} {arrow}"
                else:
                    name = f"{self.team_title(i)} {arrow}"
            cells[0].config(text=name)
        note,color = f"Terakhir masuk kotak: {self.last_entry}",MUTED
        if p.resumed and p.samples and 0<=p.samples[-1][0]-p.resumed[1]<15:
            note = f"Laga dilanjutkan. Hitungan sejak {time.strftime('%H:%M',time.localtime(p.resumed[0]))} ikut dipakai."
        shot = p.results.latest(p.samples[-1][0]) if p.samples and p.tracker.teams else None
        if shot:
            note = f"Tembakan {self.named(p.tracker.teams[int(shot[0]=='b')])}: {shot[1]}"
            big = big_save_text(p,p.samples[-1][0],dict(zip("ab",map(self.named,p.tracker.teams))))
            if big:
                note,color = big,GOLD
        if not p.tracker.teams:
            note,color = "Mengenali warna kaus. Klik Atur tim kalau warnanya salah.",GOLD
        elif uncertain:
            note,color = "Arah serangan belum pasti. Hitungan bisa tertunda.",GOLD
        self.note.config(text=note,fg=color)

    def draw(self, rgb, tempo, now=None):
        if now is None:
            now = time.monotonic()
        shots = self.patterns.shots
        stamp = (len(shots.done),shots.told)
        if now-self.last_update>=.25 or stamp!=getattr(self,"last_shots",None):
            self.last_shots = stamp
            self.refresh(tempo,now)
            self.update_numbers(now)
            self.last_update=now
        else:
            self.sync_play(now)
        p = self.patterns
        teams = p.tracker.markers.update(rgb, now, p.tracker, p.last)
        movement, arrows = visible_motion(teams, p, now)
        source = (p.tracker.markers,p.tracker.teams,p.tracker.direction,p.paused,self.mark.get())
        mode = p.tracker.orientation
        active = (not p.paused and not self.blocked and bool(p.tracker.teams)
                  and (not mode.conflict or mode.manual) and all(teams))
        shown,estimated = self.count_display.resolve(movement,source,now,active)
        state = source,estimated,shown is None,bool(p.defense.lines),bool(p.defense.marks),bool(p.defense.estimated)
        if state!=self.count_source or now-self.last_count>=.2:
            self.update_counts(shown,estimated)
            self.last_count,self.count_source = now,state
        h,w = rgb.shape[:2]
        ratio = min(self.preview.winfo_width()/w, self.preview.winfo_height()/h)
        width,height = max(1,int(w*ratio)),max(1,int(h*ratio))
        frame = cv2.resize(rgb,(width,height),interpolation=cv2.INTER_LINEAR)
        if self.mark.get():
            draw_penalty(frame,p,now)
            for color,team in zip(PENS,teams):
                for marker in team:
                    x,y = marker.x,marker.y
                    arrow = arrows.get(id(marker))
                    pen = color
                    u,v = round(x*width/640),round(y*height/360)
                    bw = max(5,round(marker.size[0]*width/1280))
                    bh = max(8,round(marker.size[1]*height/720))
                    cv2.rectangle(frame,(u-bw,v-bh),(u+bw,v+bh),pen,1,cv2.LINE_AA)
                    if arrow:
                        start = max(0,min(width-1,u))
                        end = max(1,min(width-2,u+18*arrow))
                        if abs(end-start)<9:
                            start = end-16*arrow
                        top = max(3,v-bh-3)
                        cv2.arrowedLine(frame,(start,top),(end,top),pen,2,cv2.LINE_AA,tipLength=.35)
            if not self.blocked:
                draw_defense(frame,p.defense,now)
            draw_penalty_players(frame,p,now)
            draw_ball(frame,p,now,self.debug_ball.get(),self.ball_overlay)
        show_frame(self.preview,frame)
