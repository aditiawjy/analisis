"""Read the statistics that the game itself shows beside its scoreboard now and then.

PES opens a blue box under the scoreboard, EA FC makes the scoreboard wider. The
digits are only four to eight pixels high, so every picture of such a panel is
kept and only their average is read, by the worker that also reads the names.
"""
import difflib
import os
import re
import subprocess
from collections import namedtuple
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from clock_reader import COLS,ROWS,digit_table

MODEL = Path(__file__).with_name("model_panel.npz")
UNIT = 950,534          # every position below, whatever the size of the video
FINE = 3                # pixels per unit in the pictures that are averaged
BOXES = {"PES":(50,66,286,116),"EA":(48,0,312,64)}

# Width of a 1, of another digit and of the percent sign, and the height of the digits.
Shape = namedtuple("Shape","one wide percent height")
# Middle of the number on the left and on the right, top of the digits, and where to look.
Row = namedtuple("Row","shape left right top room")
ROW = {"PES":Row(Shape(6.65,6.65,11.4,9.8),125.4,208.4,96.2,24),
       "atas":Row(Shape(3.2,5.3,7.2,7.6),150.2,256.3,28.,13),
       "bawah":Row(Shape(3.2,5.3,7.2,6.1),150.2,256.3,44.2,13),
       "besar":Row(Shape(4.2,6.4,9.,8.),165.2,191.8,35.6,11)}
# The title of each row and where it stands.
TITLE = {"PES":(84,72,252,89),"atas":(165,26,241,38),"bawah":(165,42.5,241,52.5),"besar":(52,4,170,16.5)}
PANELS = {"PES":("PES",),"EA":("atas","bawah"),"EA besar":("besar",)}

# What is counted: how many digits, whether a percent sign follows them, and which numbers make sense.
KINDS = {"penguasaan":((2,),True,10,90),"tembakan":((1,2),False,0,45),"tepat":((1,2),False,0,30),
         "pojok":((1,2),False,0,25),"operan":((2,3),False,30,999),"akurasi":((2,),True,40,99),
         "pelanggaran":((1,2),False,0,35)}
WORDS = {"penguasaan":"penguasaan bola","tembakan":"tembakan","tepat":"tepat sasaran","pojok":"sepak pojok",
         "operan":"operan","akurasi":"akurasi operan","pelanggaran":"pelanggaran"}
SHORT = {"penguasaan":"bola","tembakan":"tembakan","tepat":"tepat","pojok":"pojok","akurasi":"akurasi operan"}    # main window
SPOKEN = {"possession":"penguasaan","passes completed (%)":"akurasi","corner kicks":"pojok","shots":"tembakan",
          "shots (on target)":"gabungan","fouls":"pelanggaran","corners":"pojok"}
BOTH = ((1,1),(2,1),(2,2)),False,0,45   # one text like 6 (5): the shots, and those of them on target
AROUND = {" ":3.1,"(":3.9,")":5.5}      # how wide PES writes these, in units
SAME = .88              # likeness of two pictures of the same title; PASSES and SHOTS reach .82
LIKELY,CLEAR = -.9,.25  # a number fits at least this well, and this much better than any other
FEWEST,MOST = 3,40      # pictures of a panel before it is read, and before it is read in any case
EVERY,GONE = .12,.5     # seconds between two pictures, and without the panel until it counts as closed
LEAD = 10.              # seconds between noticing a corner and the panel that PES opens while it is waited for
UNSEEN = 4.             # the names on the scoreboard are read every two seconds, so a panel this much later is still theirs


def strip(rgb,x0,y0,x1,y1):
    h,w = rgb.shape[:2]
    top = round(y0*h/UNIT[1])
    return rgb[top:max(top+1,round(y1*h/UNIT[1])),round(x0*w/UNIT[0]):round(x1*w/UNIT[0])]


def visible(rgb):
    """The kind of panel that seems to be shown, or None. Cheap enough for every picture."""
    calm = [strip(rgb,*box).reshape(-1,3).astype(np.int16) for box in
            ((60,88.5,274,92),(84,95,108,108),(146,95,188,108),(228,95,252,108))]
    r,g,b = np.concatenate(calm).T
    if ((b>r+12)&(b>g+12)&(r<110)).mean()>.9:
        return "PES"

    def white(*box):
        return (strip(rgb,*box).min(axis=2)>185).mean()>.9
    if not white(100,21.5,136,25) or (strip(rgb,172,2,250,18).max(axis=2)<80).mean()<.9:
        return None
    foot = strip(rgb,102,63,250,77).astype(np.int16)
    level = foot.mean(axis=2)
    if ((np.ptp(foot,axis=2)<26)&(level>80)&(level<220)).mean()<.85:
        return None                     # two players compared: their names stand there
    if white(140,21.5,303,25) and white(172,38,234,42):
        return "EA"
    if white(220,21.5,254,25) and white(142,22,214,30) and not white(262,22,300,25):
        return "EA besar"
    return None


def flatten(rgb,box):
    """The grey picture of one part of the video, always at the same size."""
    h,w = rgb.shape[:2]
    a,b = w/UNIT[0],h/UNIT[1]
    left,top = int(box[0]*a),int(box[1]*b)
    part = rgb[top:int(box[3]*b)+2,left:int(box[2]*a)+2]
    grey = cv2.transform(part,np.full((1,3),1/3,np.float32))
    matrix = np.float32([[a/FINE,0,box[0]*a-left+(a/FINE-1)/2],[0,b/FINE,box[1]*b-top+(b/FINE-1)/2]])
    size = round((box[2]-box[0])*FINE),round((box[3]-box[1])*FINE)
    return cv2.warpAffine(grey,matrix,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def cut(picture,frame,box):
    x0,y0 = frame[:2]
    return picture[max(0,round((box[1]-y0)*FINE)):round((box[3]-y0)*FINE),
                   max(0,round((box[0]-x0)*FINE)):round((box[2]-x0)*FINE)]


def ink(grey,light):
    """How much each pixel differs from the background, 0 to 1: light letters on dark or the other way round."""
    away = grey.astype(np.float32)-float(np.median(grey))
    if not light:
        away = -away
    return np.clip(away/max(12.,float(np.percentile(away,98.5))),0,1.2)


def steady(pictures,frame,part):
    """Average of each run of pictures that show the same panel, in the order in which they came."""
    runs = []
    for picture in pictures:
        small = cv2.resize(cut(picture,frame,part),None,fx=1/3,fy=1/3,interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small -= small.mean()
        small /= max(1e-6,float(np.linalg.norm(small)))
        if runs:
            mean = runs[-1][1]/len(runs[-1][0])
            if float(small@mean)/max(1e-6,float(np.linalg.norm(mean)))>.9:
                runs[-1][0].append(picture)
                runs[-1][1] += small
                continue
        runs.append([[picture],small.copy()])
    return [np.mean(np.stack(run),axis=0,dtype=np.float32) for run,_ in runs if len(run)>=FEWEST]


def match_title(picture,frame,row,titles):
    """(statistic, likeness, shift in units) of the known title that looks most like this one."""
    x0,y0,x1,y1 = TITLE[row]
    room = max(x0-5,frame[0]),max(y0-3,frame[1]),x1+5,y1+3
    seen = ink(cut(picture,frame,room),row in ("PES","besar"))
    best = "",-1.,(0.,0.)
    for name,known in titles.items():
        kind,_,statistic = name.partition("_")
        if kind!=row or known.shape[0]>seen.shape[0] or known.shape[1]>seen.shape[1]:
            continue
        _,likeness,_,at = cv2.minMaxLoc(cv2.matchTemplate(seen,known,cv2.TM_CCOEFF_NORMED))
        if likeness>best[1]:
            best = statistic,likeness,(at[0]/FINE+room[0]-x0,at[1]/FINE+room[1]-y0)
    return best


def read_title(picture,frame,executable):
    """What Tesseract makes of a PES title that was never seen before."""
    letters = ink(cut(picture,frame,TITLE["PES"]),True)
    page = 255-cv2.copyMakeBorder(np.clip(cv2.resize(letters,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)*255,0,255)
                                  .astype(np.uint8),20,20,20,20,cv2.BORDER_CONSTANT,value=0)
    h,w = page.shape
    result = subprocess.run([executable,"stdin","stdout","--psm","7"],input=f"P5\n{w} {h}\n255\n".encode()+page.tobytes(),
                            capture_output=True,timeout=6,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                            env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    text = re.sub(r"[^a-z ]","",result.stdout.decode(errors="replace").lower()).strip()
    found = difflib.get_close_matches(text,[re.sub(r"[^a-z ]","",k).strip() for k in SPOKEN],1,.8)
    return next((v for k,v in SPOKEN.items() if found and re.sub(r"[^a-z ]","",k).strip()==found[0]),"")


def slots(text,middle,shape):
    """Middle of every character of a text that is centred on `middle`, and its whole width."""
    wide = [AROUND.get(c) or (shape.percent if c=="%" else shape.one if c=="1" else shape.wide) for c in text]
    edge = np.cumsum([0,*wide])+middle-sum(wide)/2
    return (edge[:-1]+edge[1:])/2,sum(wide)


def windows(letters,corner,middles,top,shape):
    """The digits around these middles, one row per window as the model wants them."""
    across = (np.arange(COLS)+.5)/COLS-.5
    xs = (np.asarray(middles)[:,None]+1.2*shape.wide*across-corner[0]).ravel()*FINE-.5
    ys = (top+shape.height*((np.arange(ROWS)+.5)/ROWS*1.1-.05)-corner[1])*FINE-.5
    xs = np.repeat(xs[None].astype(np.float32),ROWS,axis=0)
    ys = np.repeat(ys[:,None].astype(np.float32),xs.shape[1],axis=1)
    found = cv2.remap(letters,xs,ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return found.reshape(ROWS,len(middles),COLS).transpose(1,0,2).reshape(len(middles),-1)


def width(letters,corner,middle,top,height,gap=2.2):
    """How wide the text around `middle` is, or None when there is none. gap: the widest one between two letters."""
    rows = letters[round((top-corner[1])*FINE):round((top+height-corner[1])*FINE)]
    inked = np.flatnonzero(rows.max(axis=0)>.45) if rows.size else ()
    if not len(inked):
        return None
    first = last = inked[np.abs(inked-(middle-corner[0])*FINE).argmin()]
    gap *= FINE
    for x in inked[inked>last]:
        if x-last>gap:
            break
        last = x
    for x in inked[inked<first][::-1]:
        if first-x>gap:
            break
        first = x
    return (last+1-first)/FINE


def read_number(letters,corner,middle,top,shape,statistic,model):
    """Every number that the text may be, with how well it fits, best first. Two numbers for a text like 6 (5)."""
    both = statistic=="gabungan"
    digits,percent,least,most = BOTH if both else KINDS[statistic]
    seen = width(letters,corner,middle,top,shape.height,8. if both else 2.2)
    if seen is None:
        return []
    plans,places = [],[]
    for count in digits:
        first,second = count if both else (count,0)
        count = first+second
        for ones in (product((0,1),repeat=count) if shape.one!=shape.wide else [(0,)*count]):
            text = "".join("1" if one else "8" for one in ones)+"%"*percent
            if both:
                text = f"{text[:first]} ({text[first:]})"
            for scale in (.98,1.03):
                size = Shape(*(v*scale for v in shape[:3]),shape.height)
                middles,whole = slots(text,middle,size)
                middles = middles[[c.isdigit() for c in text]]
                for dx,dy in product((-.7,0,.7),(-.35,.2)):
                    places.append(windows(letters,corner,middles+dx,top+dy,size))
                    plans.append((ones,first,whole-(1.9 if both else .7)))
    chances = np.log(digit_table(np.concatenate(places),model)[:,:10]+1e-5)
    best,row = {},0
    for (ones,first,whole),place in zip(plans,places):
        table = chances[row:row+len(place)].copy()
        row += len(place)
        if shape.one!=shape.wide:
            table[np.array(ones,bool)[:,None]!=(np.arange(10)==1)] = -99.
        order = np.argsort(-table,axis=1)[:,:3]
        loss = .4*max(0.,abs(seen-whole)-1.)
        for chosen in product(*order):
            parts = [part for part in (chosen[:first],chosen[first:]) if part]
            numbers = tuple(int("".join(map(str,part))) for part in parts)
            if any(len(part)>1 and part[0]==0 for part in parts) or not least<=numbers[0]<=most or numbers[-1]>numbers[0]:
                continue
            number = numbers if both else numbers[0]
            fit = float(np.mean([line[d] for line,d in zip(table,chosen)]))-loss
            if fit>best.get(number,-20.):
                best[number] = fit
    return sorted(best.items(),key=lambda item:-item[1])


def choose(left,right,statistic):
    """The two numbers of a row, or None while another reading fits nearly as well."""
    if not left or not right:
        return None
    if statistic=="penguasaan":         # EA FC cuts the decimals off, so 99 is a common sum
        pairs = sorted(((a+b-(0 if 99<=x+y<=100 else .3),(x,y)) for x,a in left[:12] for y,b in right[:12]
                        if 99<=x+y<=101),reverse=True)
        if pairs and pairs[0][0]>=2*LIKELY and (len(pairs)<2 or pairs[0][0]-pairs[1][0]>=CLEAR):
            return pairs[0][1]
        return None
    short = statistic not in KINDS or 1 in KINDS[statistic][0]
    for side in (left,right):
        # Nothing else proves a count of one digit, and a blurred 4 looks much like an 8:
        # the worse the number fits, the further it has to be ahead.
        clear = max(CLEAR,-2*side[0][1]) if short else CLEAR
        if side[0][1]<LIKELY or len(side)>1 and side[0][1]-side[1][1]<clear:
            return None
    return left[0][0],right[0][0]


def read_panel(kind,pictures,model,titles,executable=None):
    """Every statistic these pictures show: {statistic: (left, right)}, and those that cannot be read surely."""
    frame = BOXES[kind.split()[0]]
    part = (84,73,234,109) if kind=="PES" else (136,24,268,54) if kind=="EA" else (52,4,204,46)
    found,unread = {},[]
    for picture in steady(pictures,frame,part):
        for name in PANELS[kind]:
            row = ROW[name]
            statistic,likeness,(dx,dy) = match_title(picture,frame,name,titles)
            if likeness<SAME:
                statistic,dx,dy = "",0.,0.
                if kind=="PES" and executable:
                    statistic = read_title(picture,frame,executable)
            if statistic not in KINDS and statistic!="gabungan":
                continue
            sides = []
            for middle in (row.left,row.right):
                x,y = middle+dx,row.top+dy
                corner = max(frame[0],x-row.room),y-3.5
                letters = ink(cut(picture,frame,(*corner,x+row.room,y+row.shape.height+3.5)),kind=="PES")
                sides.append(read_number(letters,corner,x,y,row.shape,statistic,model))
            pair = choose(*sides,statistic)
            shown = ("tembakan","tepat") if statistic=="gabungan" else (statistic,)
            if pair:
                found.update(zip(shown,zip(*pair) if len(shown)>1 else (pair,)))
            else:
                unread += shown
    if any(aimed>tried for aimed,tried in zip(found.get("tepat",()),found.get("tembakan",()))):
        unread += [found.pop(name) and name for name in ("tepat","tembakan")]
    return found,unread


@lru_cache(maxsize=1)
def load_model(path=MODEL):
    """The digits and the titles, or None twice when the file is missing."""
    if not Path(path).exists():
        return None,None
    with np.load(path) as data:
        titles = {name[6:]:data[name].astype(np.float32)/200 for name in data.files if name.startswith("judul_")}
        return {name:data[name].astype(np.float32) for name in "abcd"},titles


# The first two in the order of the names on the scoreboard; when the panel opened, and the minute of the match.
# awaited: PES shows its corners while the next one is waited for, which is not in the number yet.
Said = namedtuple("Said","first second time minute awaited",defaults=(False,))


def spoken(name,first,second,minute,words=WORDS,when="menit {}"):
    sign = "%"*KINDS[name][1]
    return f"{words[name]} {first}{sign} - {second}{sign}"+(f" ({when.format(minute)})" if minute else "")


def fields(said):
    """Columns for the log. What the game never showed stays empty."""
    row = {}
    for name in KINDS:
        value = said.get(name)
        row.update({f"resmi_{name}_1":value.first if value else "",f"resmi_{name}_2":value.second if value else "",
                    f"resmi_{name}_menit":value.minute if value else ""})
    return row


class OfficialStats:
    """What the game itself said about this match."""
    def __init__(self):
        self.model,self.titles = load_model()
        self.executable = None
        self.forget()

    def forget(self):
        """The user starts from zero."""
        self.said = {}          # statistic: Said
        self.doubt = {}         # a count lower than the one before; the next panel decides
        self.kind,self.pictures = None,[]
        self.began = self.seen = self.taken = float("-inf")
        self.minute = ""
        self.queue,self.job = [],None

    def leave(self,seen):
        """Another match is on, and the one before was last seen then. What opened later belongs to this one."""
        if seen is None:
            return self.forget()
        fresh = lambda when:when>seen+UNSEEN
        kept = lambda table:{name:s for name,s in table.items() if fresh(s.time)}
        # A count lower than the one of the match before was in doubt until now.
        self.said,self.doubt = {**kept(self.doubt),**kept(self.said)},{}
        self.queue = [panel for panel in self.queue if fresh(panel[2])]
        if self.job and not fresh(self.job[1]):
            self.job = None
        if not fresh(self.began):
            self.kind,self.pictures = None,[]

    def known(self,seen):
        """What was said about the match whose names were last seen then. Without the names nobody can tell."""
        return {name:s for name,s in self.said.items() if seen is None or s.time<=seen+UNSEEN}

    def observe(self,rgb,now,minute=""):
        """Keep the pictures of a panel while it is shown. Call for every picture, replays included."""
        if self.model is None or 0<=now-self.taken<EVERY:
            return
        self.taken = now
        kind = visible(rgb)
        if self.pictures and (len(self.pictures)>=MOST or (kind!=self.kind if kind else now-self.seen>GONE)):
            self.close()
        if kind:
            if not self.pictures:
                self.kind,self.began,self.minute = kind,now,""
            self.pictures.append(flatten(rgb,BOXES[kind.split()[0]]))
            self.seen = now
            self.minute = self.minute or minute.lstrip("~").split(":")[0]

    def close(self):
        if len(self.pictures)>=FEWEST:
            self.queue.append((self.kind,self.pictures,self.began,self.minute))
        self.pictures = []

    def poll(self,worker):
        """Read the panels that wait, on the worker. Returns the statistics that are new."""
        news = []
        if self.job and self.job[0].done():
            (job,when,minute,kind),self.job = self.job,None
            try:
                found = job.result()[0]
            except (OSError,subprocess.SubprocessError,ValueError,cv2.error) as error:
                print(f"Panel statistik gagal dibaca: {error}",flush=True)
                found = {}
            news = [name for name,pair in found.items()
                    if self.accept(name,Said(*pair,when,minute,kind=="PES" and name=="pojok"))]
        if self.job is None and self.queue:
            kind,pictures,when,minute = self.queue.pop(0)
            self.job = worker.submit(read_panel,kind,pictures,self.model,self.titles,self.executable),when,minute,kind
        return news

    def accept(self,name,new):
        if new.minute.isdigit() and any(s.minute.isdigit() and int(s.minute)>int(new.minute)+2 for s in self.said.values()):
            # The clock went back: those numbers belong to a match before this one.
            self.said.clear()
            self.doubt.clear()
        old = self.said.get(name)
        if old and not KINDS[name][1] and any(a<b for a,b in zip(new[:2],old[:2])):
            # A count never falls, so one of the two was misread.
            before = self.doubt.get(name)
            self.doubt[name] = new
            if not before or any(a<b for a,b in zip(new[:2],before[:2])):
                return False
        self.doubt.pop(name,None)
        self.said[name] = new
        return old is None or old[:2]!=new[:2]

    def refute(self,shots):
        """Drop a shots panel that cannot be about the whole match. shots: (time, 0 or 1 for the name on the board).

        EA FC also shows the last minutes alone: 5 - 0 in the 88th minute of NED - MAR, after MAR had
        shot six times. One shot too many may be a misreading of ours. The panel shares its time with
        the possession it stood under, and that is about the same minutes.
        """
        said = self.said.get("tembakan")
        if not said or all(sum(k==side and t<said.time for t,k in shots)<said[side]+2 for side in (0,1)):
            return []
        gone = [name for name,s in self.said.items() if s.time==said.time]
        for name in gone:
            del self.said[name]
        return gone

    def counted(self,name,order,events,late=0.):
        """What teams a and b have by now: the game's own number and the events seen since, or None.

        order: 1 or -1 when team a is named first or second. late: seconds in which
        an event is noticed that the panel already counted.
        """
        said = self.said.get(name)
        if not said or not order:
            return None
        since = said.time-LEAD if said.awaited else said.time+late
        return {key:number+sum(k==key and t>since for t,k,*_ in events)
                for key,number in zip("ab",said[:2][::order])}

    def text(self,names=("",""),only=KINDS,words=WORDS,when="menit {}"):
        """What is known, in one line and in the order of the names on the scoreboard."""
        parts = [spoken(name,*self.said[name][:2],self.said[name].minute,words,when)
                 for name in KINDS if name in self.said and name in only and name in words]
        return f"Angka resmi gim{f' ({names[0]} - {names[1]})' if all(names) else ''}:  "+"  ·  ".join(parts) if parts else ""

    def dump(self):
        return {name:list(said) for name,said in self.said.items()}

    def load(self,data,at):
        """Take over what an earlier run of the program read. at: its times on the clock running now."""
        for name,(first,second,then,minute,*awaited) in data.items():
            if name in KINDS and (name not in self.said or self.said[name].time<at(then)):
                self.said[name] = Said(int(first),int(second),at(then),str(minute),any(awaited))
