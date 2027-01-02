"""The two name plates at the bottom of the video: who is on the ball, by name.

The game shows on each side the player of that team who has the ball or is
nearest to it. A plate looks the same every time that player is shown, so one
picture of it is kept per player and Tesseract only reads those few pictures.
The left plate belongs to the team that attacks to the right.
"""
import difflib
import re
import subprocess
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


# x0, x1, y0, y1 of number and name on the left and on the right, as shares of
# the picture; then the rows of the stamina bar above them.
LAYOUTS = {
    "PES":(((.0877,.226,.914,.942),(.775,.9135,.914,.942)),(.900,.916)),
    "EA":(((.0535,.232,.905,.944),(.768,.944,.905,.944)),(.890,.903)),
}
FRAME = .944,.956   # shares of the width between which the white line at the right end of an EA plate stands
BADGE = .12         # share of an EA plate, at its inner end, where some players have a small badge
SHAPE = 132,14      # size at which two plates are compared
SAME = .87          # likeness of two pictures of the same plate; BERG 6 and BERGE 8 reach .85
NUMBER,FITS = .11,.92   # share of a plate that holds the number, and its likeness; 22 and 23 MARTINEZ reach .91
LIKE = .8           # good enough for a plate that was shown too shortly to be read
CLOSE = .85         # likeness of the number then, once it is clear that the plate does not come back
READ = 3,8,20,60    # Tesseract reads the plate after it was seen this often
INK = (.35,.45,0),(.25,.75,.5)      # where ink begins and how soft its edge is, and sharpening; used in turn, as each fails on other letters
SPELLING = Path(__file__).with_name("nama_pemain.txt")      # names as a person read them
ALIKE = str.maketrans("CDGQVWYJ","OOOOUUUI")      # letters the reader takes for each other on small plates
ALIKE_NEARLY = .8   # likeness once those count as the same
ANYWHERE = .85      # likeness of the last name to one of those with another number, or with none
NEARLY = .75        # likeness to one of those; KANE and MANE, both 10, reach .71


def cut(rgb,box):
    h,w = rgb.shape[:2]
    x0,x1,y0,y1 = box
    return rgb[round(y0*h):round(y1*h),round(x0*w):round(x1*w)]


def frame(rgb):
    """Column of the white line at the right end of an EA plate, or None. The last digit stands right before it."""
    h,w = rgb.shape[:2]
    left,right = (round(share*w) for share in FRAME)
    part = rgb[round(.9*h):round(.945*h),left-4:right].max(axis=2).astype(np.float32)
    # A digit does not reach from the top to the bottom of the plate.
    dark = np.sort(part,axis=0)[:max(1,len(part)//5)].mean(axis=0)
    column = int(dark[4:].argmax())
    return left+column if dark[4+column]-np.median(part[:,:4])>=30 else None


def bar(rgb,layout,side):
    """Share of the stamina bar that is filled, or None when there is no plate."""
    boxes,(top,bottom) = LAYOUTS[layout]
    h,w = rgb.shape[:2]
    x0,x1 = boxes[side][:2]
    left = {"PES":(.093,.784),"EA":(.055,.777)}[layout][side]
    full = {"PES":.128,"EA":.163}[layout]
    xs = np.arange(round(left*w),round((left+full)*w))
    r,g,b = np.moveaxis(rgb[round(top*h):max(round(bottom*h),round(top*h)+2),xs].astype(np.int16),2,0)
    fresh = (g-r>=65)&(g-b>=60) if layout=="PES" else (g-r>=42)&(b-r>=8)&(g>110)
    column = fresh.any(axis=0)
    if column[:max(3,round(.12*len(xs)))].mean()<.7:
        return None
    # Below the bar the plate darkens the grass.
    plate = cut(rgb,boxes[side]).max(axis=2)
    if np.percentile(plate,30)>.86*np.median(rgb[round((top-.03)*h):round((top-.01)*h),xs].max(axis=2)):
        return None
    filled = np.flatnonzero(column)
    return float((filled[-1]+1)/len(xs))


def signature(light):
    """The letters of a plate, comparable between pictures of any size."""
    small = cv2.resize(light,SHAPE,interpolation=cv2.INTER_AREA if light.shape[1]>SHAPE[0] else cv2.INTER_LINEAR).astype(np.float32)
    low,high = np.percentile(small,30),np.percentile(small,98)
    small = np.clip((small-low)/max(high-low,30)-.35,0,.65)
    small -= small.mean()
    size = np.linalg.norm(small)
    return small/size if size>1e-6 else None


def likeness(a,b):
    """Best match of two signatures when one is moved by up to two dots."""
    best = -1.
    for dx in (-2,-1,0,1,2):
        best = max(best,float((a[:,2:-2]*np.roll(b,dx,axis=1)[:,2:-2]).sum()))
    return best


def number(light,side):
    """The number on a plate, comparable like signature(), or None. Two players may have the same name."""
    n = round(NUMBER*light.shape[1])
    small = cv2.resize(light[:,:n] if side==0 else light[:,-n:],(16,16),interpolation=cv2.INTER_LINEAR).astype(np.float32)
    low,high = np.percentile(small,30),np.percentile(small,98)
    if high-low<30:
        return None
    small = np.clip((small-low)/(high-low)-.2,0,.8)
    small -= small.mean()
    return small/np.linalg.norm(small)


def same_number(a,b):
    """Best match of two numbers when one is moved by up to one dot; 1 when one cannot be seen."""
    if a is None or b is None:
        return 1.
    return max(float((a*np.roll(b,(dy,dx),(0,1))).sum()) for dy in (-1,0,1) for dx in (-1,0,1))


def for_reading(light,ink=INK[0]):
    """Large black letters on white, as Tesseract likes them (PGM bytes)."""
    start,soft,sharp = ink
    scale = 72/light.shape[0]
    light = cv2.resize(light,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    if sharp:
        light = light+sharp*(light-cv2.GaussianBlur(light,(0,0),5))
    low,high = np.percentile(light,20),np.percentile(light,99.3)
    ink = np.clip(((light-low)/max(high-low,40)-start)/soft,0,1)
    page = cv2.copyMakeBorder((255-255*ink).astype(np.uint8),24,24,24,24,cv2.BORDER_CONSTANT,value=255)
    return f"P5\n{page.shape[1]} {page.shape[0]}\n255\n".encode()+page.tobytes()


DIGITS = str.maketrans("IL|!OQDSBGZ","11110005892")
LETTERS = str.maketrans("0158!|$#","OISBIISE")
STROKES = "|","!","|!","!|"     # a 1 is often read as one of these


def parse(text,side):
    """Number and name; the number is at the outer end of the plate."""
    text = re.sub(r"(?<=\d)\?","9",text.upper())        # 19 is often read as 1?, which must not become a keeper's 1
    if re.match(r"\W*\d[&%@]",text) if side==0 else re.search(r"\d[&%@]\W*$",text):
        return None                                     # a digit nobody can tell
    text = re.sub(r"[^\w.'|!$# -]|_"," ",text).strip(" .'-")
    # A short name is sometimes read as one word with its number.
    text = re.sub(r"^(\d{1,2})(?=[^\W\d][\w.])",r"\1 ",text) if side==0 else re.sub(r"(?<=[^\W\d]{2})(\d{1,2})$",r" \1",text)
    words = text.split()
    outer,inner = (0,1) if side==0 else (-1,-2)
    while len(words)>2 and not any(c.isalnum() for c in words[outer]):
        if words[outer] in STROKES and not any(c.isdigit() for c in words[inner]):
            break               # not the edge of the plate beside the number, but the number itself
        words.pop(outer)
    if len(words)<2:
        return None
    number = words.pop(outer)
    number = "1" if number in STROKES else number.translate(DIGITS)
    name = " ".join(words).translate(LETTERS)
    name = re.sub(r"^[^A-ZÀ-Þ]+|[^A-ZÀ-Þ]+$","",name)
    # GER - ARG, 31 December 2026: DI MARIA 11 was read as DI MARIA III 1, and number 1 is the keeper.
    strokes = r"^I{2,3} (?=.)" if side==0 else r"(?<=.) I{2,3}$"
    if number=="1" and re.search(strokes,name):
        number,name = "11",re.sub(strokes,"",name)
    name = re.sub(r"^[A-Z] (?=[A-Z]\. ?[A-Z])","",name)       # the edge of the plate read as a letter
    # VV. OSIMHEN, DO. AKPEYI, G6. ALABA: the edge of the first letter read as a second one.
    first = re.match(r"([A-Z])([A-Z\d])\.",name)
    if first and (first[1]==first[2] or first[2].isdigit() or any(first[1] in g and first[2] in g for g in INITIALS)):
        name = name[0]+name[2:]
    if not re.fullmatch(r"[1-9]\d?",number) or sum(c.isalpha() for c in name)<3:
        return None
    return int(number),name


def read_plate(executable,page):
    result = subprocess.run([executable,"stdin","stdout","--psm","6"],input=page,capture_output=True,timeout=6,
                            check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    return result.stdout.decode("utf-8",errors="replace")


class NamePlates:
    def __init__(self,executable=None):
        self.executable = executable
        self.layout = None
        self.votes = Counter()
        self.reset()

    def reset(self):
        self.known = [[],[]]     # per side: signature, readings, times seen, tries
        self.now = [None,None]   # index of the plate shown now
        self.stamina = [None,None]
        self.frames = deque(maxlen=15)      # where the right plate of EA ended in the last pictures
        self.job = None

    def find_layout(self,rgb):
        for name in LAYOUTS:
            if bar(rgb,name,0) is not None and bar(rgb,name,1) is not None:
                self.votes[name] += 1
        if self.votes:
            (name,count),*rest = self.votes.most_common()
            if count>=5 and count>=3*sum(c for _,c in rest):
                self.layout = name

    def observe(self,rgb):
        """Recognise both plates in this picture."""
        if self.layout is None:
            self.find_layout(rgb)
        self.now = [None,None]
        self.stamina = [None,None]
        if self.layout is None:
            return self.now
        for side in (0,1):
            self.stamina[side] = bar(rgb,self.layout,side)
            if self.stamina[side] is None:
                continue
            box = LAYOUTS[self.layout][0][side]
            if self.layout=="EA" and side==1:       # a video found a few dots off would lose part of the number
                self.frames.extend(x for x in (frame(rgb),) if x is not None)
                if self.frames:
                    w = rgb.shape[1]
                    box = box[0],(sorted(self.frames)[len(self.frames)//2]-max(2,round(.0025*w)))/w,*box[2:]
            light = cut(rgb,box).max(axis=2).astype(np.float32)
            seen = signature(light)
            if seen is None:
                continue
            digits,plates,fits = number(light,side),self.known[side],[]
            for k,p in enumerate(plates):
                score = likeness(p["sign"],seen)
                if score>=SAME and (fit := same_number(p["digits"],digits))>=FITS:
                    fits.append((score+fit,k))
            if not fits:
                plates.append(dict(sign=seen,digits=digits,read=[],weight=[],turn=1,seen=0,light=None,page=None))
            best = max(fits)[1] if fits else len(plates)-1
            plate = plates[best]
            plate["seen"] += 1
            # The grass behind the letters changes; the mean picture shows only the letters.
            if plate["light"] is None or plate["light"][0].shape!=light.shape:
                plate["light"] = [light,1]
            elif plate["light"][1]<READ[-1]:
                plate["light"][0] += light
                plate["light"][1] += 1
                if plate["light"][1] in (3,6,12,24):
                    mean = plate["light"][0]/plate["light"][1]
                    plate["sign"],plate["digits"] = signature(mean),number(mean,side)
            if plate["seen"] in READ:
                page = plate["light"][0]/plate["light"][1]
                if self.layout=="EA":       # else the badge is read as a letter or two
                    n = round(BADGE*page.shape[1])
                    page[:,slice(-n,None) if side==0 else slice(0,n)] = np.percentile(page,20)
                turn = READ.index(plate["seen"])
                plate["page"],plate["turn"] = for_reading(page,INK[turn%len(INK)]),turn+1
            self.now[side] = best
        return self.now

    def poll(self,worker):
        """Let Tesseract read one plate at a time, without waiting for it."""
        if self.job is not None:
            plate,side,job,turn = self.job
            if not job.done():
                return
            self.job = None
            try:
                found = parse(job.result(),side)
            except (OSError,subprocess.SubprocessError,ValueError):
                found = None
            if found:
                plate["read"].append(found)
                plate["weight"].append(turn)
        if not self.executable:
            return
        waiting = [(len(p["read"]),-p["seen"],i,side) for side in (0,1) for i,p in enumerate(self.known[side]) if p["page"]]
        if waiting:
            _,_,i,side = min(waiting)
            plate = self.known[side][i]
            page,plate["page"] = plate["page"],None
            self.job = plate,side,worker.submit(read_plate,self.executable,page),plate["turn"]

    def player(self,side):
        """Number and name on the plate shown now, or None while they are not known."""
        i = self.now[side]
        return None if i is None else self.name(side,i)

    def name(self,side,i,late=False):
        """late: the plate had time enough to be read, but was only up for a moment."""
        plate = self.known[side][i]
        if not plate["read"]:
            fits = CLOSE if late and plate["seen"]<READ[0] else FITS
            near = [(likeness(p["sign"],plate["sign"]),k) for k,p in enumerate(self.known[side])
                    if p["read"] and same_number(p["digits"],plate["digits"])>=fits]
            if not near or max(near)[0]<LIKE:
                return None
            plate = self.known[side][max(near)[1]]
        return spelled(agreed(plate["read"],plate["weight"]))


def agreed(readings,weights=()):
    """What most readings of one plate say; the names may differ by a letter. Later ones, from a clearer picture, weigh more."""
    if not readings:
        return None
    weights = weights if len(weights)==len(readings) else [1]*len(readings)
    votes = Counter()
    for (n,_),weight in zip(readings,weights):
        votes[n] += weight
    names = [name for _,name in readings]
    like = lambda a:sum(weight*difflib.SequenceMatcher(None,a,b).ratio() for b,weight in zip(names,weights))
    return votes.most_common(1)[0][0],max(names,key=like)


@lru_cache(1)
def spellings():
    """Names by number from the list, 0 for those without one; without the file everything stays as it was read."""
    found = {}
    try:
        lines = SPELLING.read_text(encoding="utf-8-sig").splitlines()
    except (OSError,UnicodeDecodeError):
        return found
    for line in lines:
        line = line.partition("=")[0]
        number,_,name = line.strip().partition(" ")
        if number.isdigit() and name.strip():
            found.setdefault(int(number),[]).append(name.strip().upper())
        elif line.strip() and not line.startswith("#"):
            found.setdefault(0,[]).append(line.strip().upper())
    return found


@lru_cache(1)
def misread():
    """Readings too far off to guess, with the number and name they stand for: 19 D. SIDIBE = O. SWWIBE in the list.

    Without a number, M. LUONGO = H. LUONGO, the number stays as it was read; it is 0 here.
    With a number behind the sign as well, 19 M. ACUNA = 17 M. AMOURA, only that number and name are meant.
    """
    try:
        lines = SPELLING.read_text(encoding="utf-8-sig").upper().splitlines()
    except (OSError,UnicodeDecodeError):
        return {}
    found = (re.fullmatch(r"\s*(?:(\d+) )?([^=]+?)\s*=\s*(.+?)\s*",line) for line in lines if not line.startswith("#"))
    return {row[3]:(int(row[1] or 0),row[2]) for row in found if row}


def parts(name):
    """The initial, or nothing, and the letters of the rest."""
    found = re.match(r"([A-ZÀ-Þ]{1,2})\d?(?:\.\s*|\s+)(?=[^\W\d]{3})",name) if not re.match(r"(DE|DI|EL|VAN|AL|LE|LA|DA|DO) ",name) else None
    return (found[1] if found else ""),re.sub(r"[^A-ZÀ-Þ]","",name[found.end():] if found else name)


def outline(text):
    """Letters of the same shape made equal; LI and IJ side by side look like a U."""
    return re.sub("LI|IJ","U",text).translate(ALIKE)


@lru_cache(1)
def listed():
    """Every name exactly as it stands in the list."""
    return {name for group in spellings().values() for name in group}


@lru_cache(1)
def everybody():
    """Every name of the list as initial and rest. EA writes no initials, so the bare last name counts as well."""
    names = listed()
    found = {name:parts(name) for name in names}
    for name in names:
        bare = re.sub(r"^[A-Z]\. ","",name)
        if bare!=name:
            found.setdefault(bare,("",parts(name)[1]))
    return found


def known_name(read):
    """The name in the list that a reading with an unlisted number means, or None. A player's number differs from game to game."""
    if read in everybody():
        return read
    first,last = parts(read)
    if len(last)<5:
        return None
    best,result = ANYWHERE,None
    for name,(initial,rest) in everybody().items():
        if abs(len(rest)-len(last))>2 or bool(first)!=bool(initial) or first and first[0]!=initial[0] and {first[0],initial[0]}!={"D","O"}:
            continue
        score = max(difflib.SequenceMatcher(None,last,rest).ratio(),
                    difflib.SequenceMatcher(None,outline(last),outline(rest)).ratio()-.01)
        if score>best:
            best,result = score,name
    return result


@lru_cache(4096)
def spelled(player):
    """The right spelling of a name that was read nearly right."""
    if player is None:
        return None
    if f"{player[0]} {player[1]}" in misread():
        number,name = misread()[f"{player[0]} {player[1]}"]
        return number or player[0],name
    # M. AMOURA is a player himself, but number 8 of Argentina is M. ACUNA.
    if player[1] in misread() and (player[1] not in listed() or misread()[player[1]][0]==player[0]):
        number,name = misread()[player[1]]
        return number or player[0],name
    if player[1] in listed():
        return player           # read letter by letter as it is written
    initial = re.fullmatch(r"([A-Z])[. ]\s*(\S.*)",player[1])
    if initial and f"{initial[1]}. {initial[2]}" in listed():
        return player[0],f"{initial[1]}. {initial[2]}"      # J KING, K.AJER: only the dot or the space was lost
    letters = lambda text:re.sub(r"[^A-Z]","",text)
    def likeness(name):
        read,right = letters(player[1]),letters(name)
        plain = difflib.SequenceMatcher(None,read,right).ratio()
        shape = difflib.SequenceMatcher(None,outline(read),outline(right)).ratio()
        return max(plain,shape if shape>=ALIKE_NEARLY else 0.)
    best = max(spellings().get(player[0],()),key=likeness,default=None)
    if best and likeness(best)>=NEARLY:
        return player[0],best
    return player[0],known_name(player[1]) or player[1]


TWINS = "17","27","79","68","56","38","89","08","06","35","58"      # digits read for each other on small plates
INITIALS = "OCGDQ","ILJT1","MNWHUV","PRBFE"


def numbers_alike(a,b):
    """One of them may be the other read wrong: one digit that looks like it, or a digit lost."""
    a,b = str(a),str(b)
    if len(a)!=len(b):
        return min(a,b,key=len) in max(a,b,key=len)
    wrong = [x+y for x,y in zip(a,b) if x!=y]
    return len(wrong)==1 and (wrong[0] in TWINS or wrong[0][::-1] in TWINS)


@lru_cache(1024)
def only_one(name):
    """Whether the list knows a single player with this name, so not TORRES, who may be FERRAN or PAU."""
    return len(name)>=5 and name in everybody() and sum(other.endswith(" "+name) for other in listed())<=1


def number_misread(a,b):
    """One name with two numbers, of which the list has one and the other differs in one digit.

    RMA - CHE, 1 January 2027: CASEMIRO was listed as 14 and 16, AZPILICUETA as 24 and 28.
    """
    x,y = str(a[0]),str(b[0])
    return (a[1]==b[1] and len(x)==len(y)==2 and sum(p!=q for p,q in zip(x,y))==1
            and sum(p[1] in spellings().get(p[0],()) for p in (a,b))==1 and only_one(a[1]))


@lru_cache(20000)
def one_man(a,b):
    """Whether two readings, number and name, are one player of one team.

    FCB - ARS, 30 December: ALABA was listed as 27, 1 and 79, and XHAKA twice as 34.
    """
    ratio = lambda x,y:difflib.SequenceMatcher(None,x,y).ratio()
    (first,last),(other,rest) = parts(a[1]),parts(b[1])
    alike = ratio(last,rest)
    if a[0]==b[0]:
        return max(alike,ratio(a[1],b[1]))>=.55
    if number_misread(a,b):
        return True
    if alike<.8 or all(p[1] in spellings().get(p[0],()) for p in (a,b)):
        return False                        # both are in the list, so there are two of them
    if first and other:                     # two of one team with the same initial and name are hardly ever seen
        return first[0]==other[0] or any(first[0] in group and other[0] in group for group in INITIALS)
    if not first and not other and " " in a[1].strip() and " " in b[1].strip() and min(len(last),len(rest))>=9:
        return alike>=.85                   # DANI CEBALLOS: written out in full
    return alike>=.85 and numbers_alike(a[0],b[0])      # TORRES 4 and TORRES 11 are two players


def same_player(a,b):
    """Two plates of one player, one of them read slightly wrong."""
    return a[0]==b[0] and difflib.SequenceMatcher(None,a[1],b[1]).ratio()>=.6
