"""Fixed scoreboard regions in video coordinates, independent of screen position."""
import json
import re
import subprocess
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from clock_reader import ClockReader


PROFILE = Path(__file__).with_name("area_papan.json")
DIGITS = Path(__file__).with_name("model_angka.npz")
FIELDS = ("menit","nama_1","skor_1","nama_2","skor_2")
STACKED = dict(zip(FIELDS, ((50,21,97,39),(122,21,153,39),(161,21,177,39),
                            (122,41,153,58),(161,41,177,58))))
LAYOUTS = {
    "bertingkat": STACKED,
    "horizontal": dict(zip(FIELDS,((104,70,153,88),(59,49,98,68),(104,49,123,68),
                                  (159,49,198,68),(134,49,153,68)))),
    "sebaris": dict(zip(FIELDS,((71,28,117,45),(124,28,166,46),(172,28,191,46),
                               (228,28,270,46),(203,28,222,46)))),
    "efootball": dict(zip(FIELDS,((150,28,190,45),(74,49,120,68),(137,49,154,68),
                                  (219,49,266,68),(186,49,203,68)))),
    "eropa": dict(zip(FIELDS,((51,42,92,60),(111,42,154,60),(160,42,181,60),
                              (216,42,256,60),(188,42,208,60)))),
    "inggris": dict(zip(FIELDS,((99,45,139,64),(142,45,184,62),(187,45,203,64),
                                (231,45,271,62),(210,45,228,64)))),
}
TEAM_CODES = set("ALB ALG ARG AUS AUT BEL BIH BOL BRA BUL CAN CHI CHN CIV CMR COL CRC CRO CZE DEN "
                 "ECU EGY ENG ESP FIN FRA GEO GER GHA GRE HUN IRL IRN IRQ ISL ISR ITA JPN KOR KSA "
                 "MAR MEX NED NGA NIR NOR NZL PAN PAR PER POL POR QAT ROU RSA RUS SCO SEN SRB SUI "
                 "SVK SVN SWE THA TUN TUR UAE UKR URU USA VEN WAL "
                 # Clubs, and countries by another code, seen on a real board. Add a code only once it was seen.
                 "ARS ASM ATM BAR CHE INT KOL LEI LEV LIL MIL MUN NAP OSA PSG RMA ROM RSO TOR UDI URY VAL".split())
# Seen less often. Two letters stand for one of these only when none of the others fits: TA is ITA, not ATA.
RARER = set("ATA BHR BVB CRI DZA EVE FCB JOR LAZ LIV MCI MLI MOS PHL TOT".split())
TEAM_CODES |= RARER


def misread(text,code):
    """An unknown name one letter away from a known one, like PSS for PSG."""
    return (text not in TEAM_CODES and code in TEAM_CODES and len(text)==len(code)
            and sum(a!=b for a,b in zip(text,code))==1)


def inside(short,text):
    """Whether these letters stand in the text in this order."""
    rest = iter(text)
    return all(letter in rest for letter in short)


def mended(text,code):
    """The same name, only read better: a letter wrong, or no code at all, like GE RR for GER.

    Every name on the boards has three letters. Two of them must agree, or GE RR would become any team.
    """
    letters = re.sub("[^A-Z]","",text)
    broken = not re.fullmatch("[A-Z]{3}",text) and re.fullmatch("[A-Z]{3}",code)
    return misread(text,code) or bool(broken and len(letters)>=2 and (inside(code,letters) or inside(letters,code)))


def whole(text):
    """The only known code that two letters can belong to, like ITA for TA.

    A thin I is often too pale to be read, and the first or last letter may be
    cut off; a wide letter in the middle does not get lost.
    """
    for known in (TEAM_CODES-RARER,RARER):
        codes = [code for code in known if len(text)==2 and any(
            code[:i]+code[i+1:]==text and (i!=1 or code[i]=="I") for i in range(3))]
        if codes:
            return codes[0] if len(codes)==1 else text
    return text


def unbroken(text):
    """A known code with a mark from the board in between, like GER for GE -R."""
    joined = re.sub(r"[^A-Z]","",text)
    return joined if len(joined)==3 and joined in TEAM_CODES else text


def profile_path(layout):
    return PROFILE.with_name(f"area_papan_{layout}.json") if layout else PROFILE


def normalized(layout):
    return {k:(x/950,y/534,u/950,v/534) for k,(x,y,u,v) in LAYOUTS[layout].items()}


PALE_GAP = 7
# How strongly a pale (r, g, b) leans towards a kit colour. Black, white and
# grey lean nowhere.
LEAN = {"Merah":(1,-.5,-.5),"Biru":(-.5,-.5,1),"Hijau":(-.5,1,-.5),"Kuning":(.5,.5,-1),
        "Oranye":(1,0,-1),"Gelap":(0,0,0),"Putih":(0,0,0)}


def pale_strips(rgb,profile):
    """Mean colour of the thin strip beside each name, None where there is none.

    The strips are one or two pixels wide and sit higher or lower beside the
    name from one match to the next.
    """
    h,w = rgb.shape[:2]
    _,top,left,middle = profile["nama_1"]
    _,below,_,bottom = profile["nama_2"]
    if below-top<.7*(middle-top):
        return None
    first,last = round(w*left)-1,round(w*profile["skor_1"][0])+1
    border = h*(middle+below)/2
    rows = []
    for y in range(max(0,round(h*top)),min(h,round(h*bottom)+1)):
        line = rgb[y,first:last].astype(float)
        light = line.mean(axis=1)
        # A dark dip between the white panel and the pale divider.
        dips = [i for i in range(1,len(light)-1)
                if light[i]>60 and light[:i].max()>light[i]+25 and light[i+1:].max()>light[i]+12]
        if dips:
            i = min(dips,key=lambda i:light[i])
            rows.append((y,i,line[i]))
    if not rows:
        return None
    column = Counter(i for _,i,_ in rows).most_common(1)[0][0]
    halves = [[c for y,i,c in rows if i==column and (y<border)==upper] for upper in (True,False)]
    return [np.mean(half,axis=0) if len(half)>=3 else None for half in halves]


def faint_order(rgb,profile,teams):
    """Order from the difference between two strips too pale to name.

    A small video blends each strip with the white panel, but the strip of a
    red team still stays redder than the other one.
    """
    strips = pale_strips(rgb,profile)
    if not strips or all(c is None for c in strips) or any(team not in LEAN for team in teams):
        return None
    first,second = (np.array(LEAN[team]) for team in teams)
    leans = [[0. if c is None else float(c@axis) for axis in (first,second)] for c in strips]
    gap = (leans[0][0]-leans[0][1])-(leans[1][0]-leans[1][1])
    if abs(gap)<PALE_GAP:
        return None
    order = 1 if gap>0 else -1
    # Every coloured team must show some of its own colour, the others none.
    for team,axis,lean,color in zip(teams,(0,1),leans[::order],strips[::order]):
        if any(LEAN[team]):
            if lean[axis]<PALE_GAP/2:
                return None
        elif color is not None and np.ptp(color)>2*PALE_GAP:
            return None
    return order


def under_order(rgb,profile,teams):
    """Order from the colour strip below each name on the European board.

    It shows the colours of the club, so both must match the shirts on the pitch.
    """
    h,w = rgb.shape[:2]
    if any(not any(LEAN.get(team,(0,))) for team in teams):
        return None
    axes = [np.array(LEAN[team]) for team in teams]
    found = []
    # The layout may sit a few pixels off, so look for the strip.
    for y in range(round(h*profile["nama_1"][3])-2,min(h,round(h*profile["nama_1"][3])+6)):
        leans = []
        for key in ("nama_1","nama_2"):
            left,_,right,_ = profile[key]
            color = rgb[y,round(w*left):round(w*right)].astype(float).mean(axis=0)
            leans.append([float(color@axis) for axis in axes])
        order = 1 if leans[0][0]+leans[1][1]>leans[0][1]+leans[1][0] else -1
        if all(row[i]>=20 and row[i]>row[1-i]+20 for row,i in zip(leans,(0,1)[::order])):
            found.append(order)
    return found[0] if len(found)>=2 and len(set(found))==1 else None


def beneath_order(rgb,profile,teams):
    """Order from the strip below each name on the English board, which shows the kits."""
    h,w = rgb.shape[:2]
    edge = round(h*profile["nama_1"][3])
    found = []
    for y in range(edge,min(h,edge+round(.012*h))):
        colors = [strip_color(rgb[y,round(w*profile[key][0]):round(w*profile[key][2])]) for key in ("nama_1","nama_2")]
        if colors[0]!=colors[1] and set(colors)==set(teams):
            found.append(1 if colors[0]==teams[0] else -1)
    return found[0] if len(found)>=2 and len(set(found))==1 else None


def kit_reading(rgb,profile,teams,layout=None):
    """Order from the two colour strips beside the names, and whether they were clear.

    A strip also shows the second colour of a kit. Too pale to name, the white
    team with some red can look redder than the red team.
    """
    if not profile or len(teams)!=2:
        return None,False
    if layout in ("eropa","inggris"):
        return (under_order if layout=="eropa" else beneath_order)(rgb,profile,teams),True
    order = clear_order(rgb,profile,teams)
    return (faint_order(rgb,profile,teams),False) if order is None else (order,True)


def kit_order(rgb,profile,teams,layout=None):
    return kit_reading(rgb,profile,teams,layout)[0]


def strip_color(strip):
    """The kit colour of these pixels, or None when they have no clear one."""
    r,g,b = np.median(strip.reshape(-1,3),axis=0)
    if max(r,g,b)<78:
        return "Gelap"
    if min(r,g,b)>190 and max(r,g,b)-min(r,g,b)<28:
        return "Putih"
    if g>max(r,b)+10:
        return "Hijau"
    if b>max(r,g)+20:
        return "Biru"
    if min(r,g)>b+28 and abs(r-g)<22:
        return "Kuning"
    if r>g+22 and g>b+23:
        return "Oranye"
    if r>max(g,b)+32:
        return "Merah"
    return None


def clear_order(rgb,profile,teams):
    h,w = rgb.shape[:2]
    colors = []
    for i in (1,2):
        _,top,left,bottom = profile[f"nama_{i}"]
        right = profile[f"skor_{i}"][0]
        if not .004<=right-left<=.015:
            return None
        gap = right-left
        strip = rgb[round(h*(top+.2*(bottom-top))):round(h*(bottom-.2*(bottom-top))),
                    round(w*(left+.14*gap)):round(w*(right-.24*gap))]
        color = strip_color(strip) if strip.size else None
        if color is None:
            return None
        colors.append(color)
    if set(colors)==set(teams) and colors[0]!=colors[1]:
        return 1 if colors[0]==teams[0] else -1


def load_profile(path=PROFILE):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in FIELDS:
            x,y,u,v = map(float,data[key])
            if not (0<=x<u<=1 and 0<=y<v<=1):
                raise ValueError(key)
            data[key] = x,y,u,v
        return data
    except (OSError,ValueError,KeyError,TypeError):
        return None


def board_crops(rgb,profile=None):
    h,w = rgb.shape[:2]
    crops = {}
    for key in FIELDS:
        if profile:
            a,b,c,d = profile[key]
        else:
            x,y,u,v = STACKED[key]
            a,b,c,d = x/950,y/534,u/950,v/534
        crop = rgb[round(b*h):round(d*h),round(a*w):round(c*w)]
        if min(crop.shape[:2])<4:
            return {}
        if key.startswith("nama") and (not profile or profile==normalized("bertingkat")):
            # Preserve the last letter on slightly right-shifted stacked boards.
            wider = rgb[round(b*h):round(d*h),round(a*w):round(c*w)+round(.004*w)]
            if wider.shape[1]>crop.shape[1] and np.median(wider[:,-1])>180:
                crop = wider
        crops[key] = crop.copy()
    if not profile:
        # Do not OCR the grass or an unrelated broadcast layout.
        for i in (1,2):
            if (crops[f"nama_{i}"].min(axis=2)>160).mean()<.42:
                return {}
            if (crops[f"skor_{i}"].max(axis=2)<100).mean()<.40:
                return {}
    return crops


def text_room(crop):
    """Free pixels around the text of a cell; 0 when its edges cut the text."""
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.int16)
    inner = gray[1:-1,1:-1]
    contrast = np.abs(gray-int(np.median(inner)))
    span = int(contrast[1:-1,1:-1].max())
    if span<45:
        return 0
    ink = contrast>.45*span
    rows,cols = np.flatnonzero(ink.any(axis=1)),np.flatnonzero(ink.any(axis=0))
    height,width = ink.shape
    if not .3*height<=rows[-1]-rows[0]+1<=.85*height or ink.mean()>=.5:
        return 0
    across,down = min(cols[0],width-1-cols[-1]),min(rows[0],height-1-rows[-1])
    return int(min(across,4)+min(down,4)) if across and down else 0


def alignment(crops):
    """How many cells hold uncut text, then how much room they leave."""
    rooms = [text_room(crop) for crop in crops.values()]
    return sum(room>0 for room in rooms),sum(rooms)


class LayoutFinder:
    """Try the last successful upper-screen layout first, without running OCR."""
    def __init__(self):
        self.profiles = {name:load_profile(profile_path(name)) or normalized(name) for name in LAYOUTS}
        self.lock = None
        self.misses = 0
        self.name = None
        self.skip = set()
        self.clocks = self.blank = 0
        self.last_clock = None
        self.fitted = True
        self.blind = 0          # readings in a row with a clock but no full score
        self.names = None       # both names on the last trusted board

    def moved(self):
        """The video sits elsewhere now: look for the board again at once instead of after eight empty readings."""
        self.lock = self.last_clock = None
        self.clocks = self.blank = self.misses = self.blind = 0
        self.skip.clear()

    def accept(self,values):
        """Trust a layout only after its clock reads twice in a row.

        Contrast alone cannot tell layouts apart: the wrong one cuts letters
        and digits in half and yields invented names and scores.
        """
        clock = values.get("menit")
        names = values.get("nama_1"),values.get("nama_2")
        if None in names or "" in names or names[0]==names[1]:
            names = None
        if names and names==self.names and self.name and self.clocks<2:
            # The same two names after a replay: this is the board from before,
            # even while its small clock is misread.
            self.clocks,self.blank = 2,0
        if clock:
            minutes,seconds = map(int,clock.split(":"))
            total = 60*minutes+seconds
            follows = self.last_clock is not None and 0<=total-self.last_clock<=180
            if self.clocks<2:
                self.clocks = self.clocks+1 if follows else 1
            self.last_clock,self.blank = total,0
            self.blind = 0 if None not in (values.get("skor_1"),values.get("skor_2")) else self.blind+1
            if self.clocks>=2 and self.fitted and self.lock and self.name in self.profiles:
                # Look here first after a replay hides the board.
                self.profiles = {self.name:self.lock,**{k:v for k,v in self.profiles.items() if k!=self.name}}
        else:
            self.blank += 1
            if self.blank>=(8 if self.clocks>=2 else 3):
                if self.clocks<2 and self.name:
                    self.skip.add(self.name)
                    if self.skip>=set(self.profiles):
                        self.skip.clear()
                self.lock = self.name = None
                self.clocks = self.blank = self.misses = self.blind = 0
                self.last_clock = None
        if self.clocks>=2 and names:
            self.names = names
        return values if self.clocks>=2 else {k:v for k,v in values.items() if k in ("menit","legacy")}

    def probe(self,rgb,crops,read):
        """Before a layout is trusted, let its clock decide between them all.

        Returns the crops of the layout whose clock reads, else the given ones.
        """
        if crops and self.clocks and self.fitted:
            return self.recentre(rgb,crops,read)
        if not crops:
            return crops
        clock = self.clocks or read(crops["menit"])
        self.fitted = alignment(crops)[0]>=4
        if clock and self.fitted:
            return crops
        for name,profile in self.aligned(rgb):
            other = board_crops(rgb,profile)
            if read(other["menit"]):
                if name!=self.name:
                    self.clocks,self.last_clock = 0,None
                self.name,self.lock,self.fitted = name,profile,True
                self.misses = self.blank = 0
                self.skip.discard(name)
                return other
        if clock:
            return crops
        for name,profile in self.profiles.items():
            if name==self.name:
                continue
            other = board_crops(rgb,profile)
            if self.quality(other)>=4 and read(other["menit"]):
                self.name,self.lock = name,{k:profile[k] for k in FIELDS}
                self.misses = self.blank = 0
                self.last_clock = None
                self.skip.discard(name)
                return other
        return crops

    def recentre(self,rgb,crops,read):
        """Look for the board again when its clock reads but its score does not.

        A video that moved a few pixels cuts the score in half, while the wide
        clock cell still reads and so keeps the old position trusted. Try after
        4, 8, 16... readings: some boards show no readable score at all.
        """
        if self.blind<4 or self.blind&(self.blind-1) or not {"skor_1","skor_2"}<=set(crops):
            return crops
        for name,profile in self.aligned(rgb,self.name):
            other = board_crops(rgb,profile)
            if read(other["menit"]):
                self.lock = profile
                return other
        return crops

    def aligned(self,rgb,only=None):
        """Best position of each layout, judged by text standing free in every cell.

        The video rarely starts exactly at the top-left of the chosen area, so
        a board sits a few pixels off and its digits would be cut in half.
        """
        found = []
        for name,profile in self.profiles.items():
            if only and name!=only:
                continue
            best = None
            for dy in range(-12,13,2):
                for dx in range(-12,13,2):
                    moved = {k:(profile[k][0]+dx/950,profile[k][1]+dy/534,
                                profile[k][2]+dx/950,profile[k][3]+dy/534) for k in FIELDS}
                    if any(x<0 or y<0 or u>1 or v>1 for x,y,u,v in moved.values()):
                        continue
                    crops = board_crops(rgb,moved)
                    cells,room = alignment(crops)
                    if cells>=4 and (best is None or room>best[0]) and self.quality(crops)>=4:
                        best = room,name,moved
            if best:
                found.append(best)
        found.sort(key=lambda s:s[0],reverse=True)
        return [(name,profile) for _,name,profile in found]

    @staticmethod
    def quality(crops):
        if not crops:
            return 0
        score = 0
        for key,crop in crops.items():
            gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
            if int(gray.max())-int(gray.min())<50:
                continue
            r,g,b = cv2.split(crop.astype(np.int16))
            if key!="menit" and ((g>r+15)&(g>b+15)).mean()>.65:
                continue
            score += 1
        return score

    def find(self,rgb):
        if self.lock:
            crops = board_crops(rgb,self.lock)
            if self.quality(crops)>=4:
                self.misses = 0
                return crops
            self.misses += 1
            if self.misses<2:
                return {}
            self.lock = None
        best = 3
        result = {}
        for dx,dy in ((0,0),(-8,0),(8,0),(0,-5),(0,5),(-16,0),(16,0)):
            for name,profile in self.profiles.items():
                if name in self.skip:
                    continue
                shifted = {k:(x+dx/950,y+dy/534,u+dx/950,v+dy/534)
                           for k,(x,y,u,v) in profile.items() if k in FIELDS}
                if any(x<0 or y<0 or u>1 or v>1 for x,y,u,v in shifted.values()):
                    continue
                crops = board_crops(rgb,shifted)
                score = self.quality(crops)
                if score>best:
                    best,self.lock,result = score,shifted,crops
                    if name!=self.name:
                        self.name,self.clocks,self.blank,self.last_clock = name,0,0,None
                    self.misses = 0
                if best==5:
                    return result
        if not result and self.skip:
            # A long replay had even the right layout passed over, and nothing else fits: MUN - LIV, 31 December 2026.
            self.skip.clear()
            return self.find(rgb)
        return result


def narrow_one(rgb):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if np.median(gray)>90 or gray.max()<135:
        return False
    mask = gray>120
    x,y,w,h = cv2.boundingRect(mask.astype("uint8"))
    return (h>=5 and h>=.36*len(gray) and 2<=w<=.53*h
            and mask[y:y+h,x:x+w].mean()>.52 and mask.sum(axis=0).max()>=h-1)


def digit_shape(rgb):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if int(gray.max())-int(gray.min())<55:
        return None
    if np.median(gray)>127:
        gray = 255-gray
    mask = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    x,y,w,h = cv2.boundingRect(mask)
    if h<4 or w<2 or h<.32*gray.shape[0]:
        return None
    return cv2.resize(mask[y:y+h,x:x+w],(20,28),interpolation=cv2.INTER_AREA)


def match_digit(shape,templates):
    if shape is None:
        return None
    # Tiny zeroes are often read as letters. Require one enclosed central
    # hole and symmetry on both axes, unlike 6, 8 and 9.
    _,holes = cv2.findContours((shape>127).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if (holes is not None and len(holes[0])==2 and np.count_nonzero(holes[0,:,3]>=0)==1
            and shape[12:16,9:11].mean()<65
            # Compression blurs one side of a thin zero, so left and right may differ
            # more than top and bottom. A 6 or 9 fails on the filled centre.
            and cv2.absdiff(shape,cv2.flip(shape,0)).mean()<38
            and cv2.absdiff(shape,cv2.flip(shape,1)).mean()<70):
        return 0
    distances = sorted((cv2.absdiff(shape,ref).mean()/255,value) for value,ref in templates.items())
    if distances and distances[0][0]<.055 and (len(distances)==1 or distances[1][0]-distances[0][0]>.04):
        return distances[0][1]


def digit_patches(rgb):
    """Each whole digit of a score cell, or None when an edge cuts through one."""
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    middle = float(np.median(gray))
    if middle>127:
        gray,middle = 255-gray,255-middle
    top = float(gray.max())
    if top-middle<55:
        return None
    ink = cv2.resize(np.clip((gray-middle)/(top-middle),0,1),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
    height,width = ink.shape
    count,labels,stats,_ = cv2.connectedComponentsWithStats((ink>.45).astype(np.uint8),connectivity=8)
    parts = sorted((i for i in range(1,count) if stats[i,3]>=.36*height and stats[i,2]>=5),key=lambda i:stats[i,0])
    if not 1<=len(parts)<=2:
        return None
    found = []
    for i in parts:
        x,y,w,h = (int(v) for v in stats[i,:4])
        if x<2 or y<2 or x+w>width-2 or y+h>height-2 or w>1.1*h:
            return None
        patch = np.where(labels==i,ink,np.minimum(ink,.45))[y:y+h,x:x+w]
        wide = max(3,min(24,round(w*24/h)))
        square = np.zeros((24,24),np.float32)
        left = (24-wide)//2
        square[:,left:left+wide] = cv2.resize(np.clip(patch,0,1).astype(np.float32),(wide,24),interpolation=cv2.INTER_AREA)
        found.append(cv2.GaussianBlur(square,(0,0),1))
    return found


def digit_chances(patch,weights):
    """How likely the shape is each of 0 to 9."""
    q = cv2.resize(patch,(12,12),interpolation=cv2.INTER_AREA)
    q = (q-q.mean())/max(1e-6,float(q.std()))
    z = np.append(q.ravel(),1)@weights
    chances = np.exp(z-z.max())
    return chances/chances.sum()


CLEAR = .99         # one reading this sure is enough when it is the known score or one goal more
UNLIKELY = .05      # weight of a score that is neither the known one nor one goal more


def with_known(chances,known):
    """The chances of a single digit, given the score of that team so far.

    A 2 of a few pixels looks like an 8, but after a 1 only the 2 makes sense.
    Another clear digit still wins, for the board may show another match.
    """
    if known is None or not 0<=known<=8:
        return chances
    weights = np.full(10,UNLIKELY)
    weights[known:known+2] = 1
    better = chances*weights
    better /= better.sum()
    # A shape that hardly looks like the digit is no evidence for it.
    return better if chances[better.argmax()]>=.3 else chances


def read_text(executable,rgb,kind,threshold=130,height=144,green=False):
    """OCR one cell. No threshold keeps the soft edges of small digits."""
    g = rgb[:,:,1] if green else cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if int(g.max())-int(g.min())<40:
        return ""
    retry_name = kind.startswith("nama") and threshold!=130
    if not retry_name:
        g = cv2.normalize(g,None,0,255,cv2.NORM_MINMAX)
    if np.median(g)<128:
        g = 255-g
    scale = max(1,min(10,height/g.shape[0]))
    g = cv2.resize(g,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    args = [executable,"stdin","stdout","--psm","7"]
    if kind=="menit":
        if threshold is not None:
            g = cv2.threshold(g,threshold,255,cv2.THRESH_BINARY)[1]
        args.extend(["-c","tessedit_char_whitelist=0123456789:"])
    elif retry_name:
        g = cv2.threshold(g,threshold,255,cv2.THRESH_BINARY)[1]
    elif kind.startswith("skor"):
        args.extend(["-c","tessedit_char_whitelist=0123456789"])
        if threshold!=130:
            args[4] = "13"
            g = cv2.threshold(g,threshold,255,cv2.THRESH_BINARY)[1]
    g = cv2.copyMakeBorder(g,24,24,24,24,cv2.BORDER_CONSTANT,value=255)
    result = subprocess.run(args,
                            input=cv2.imencode(".png",g)[1].tobytes(),capture_output=True,
                            timeout=3,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    return result.stdout.decode(errors="ignore").strip().upper()


def read_code(executable,rgb):
    """Read a short team code from only its letters, without the panel edges."""
    g = cv2.normalize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None,0,255,cv2.NORM_MINMAX)
    if np.median(g)>128:
        g = 255-g
    mask = cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    count,_,stats,_ = cv2.connectedComponentsWithStats(mask,connectivity=8)
    letters = [stats[i] for i in range(1,count) if .35*len(g)<=stats[i,3]<.95*len(g) and stats[i,2]>=2]
    if not letters:
        return ""
    x,y = (max(0,min(r[k] for r in letters)-1) for k in (0,1))
    u,v = (max(r[k]+r[k+2] for r in letters)+1 for k in (0,1))
    g = 255-g[y:v,x:u]
    scale = 72/g.shape[0]
    g = cv2.resize(g,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    best = ""
    for binary in (False,True):
        if binary:
            g = cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        image = cv2.copyMakeBorder(g,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
        result = subprocess.run([executable,"stdin","stdout","--psm","8","-c",
                                 "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-'"],
                                input=cv2.imencode(".png",image)[1].tobytes(),capture_output=True,
                                timeout=3,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        text = result.stdout.decode(errors="ignore").strip(" .-'\r\n\f\t").upper()
        if text in TEAM_CODES:
            return text
        best = best or text
    return best


def parse_clock(text):
    match = re.fullmatch(r"(\d{1,3})\s*[:.]?\s*(\d{2})",text)
    if match and int(match[1])<=130 and int(match[2])<60:
        return f"{int(match[1]):02d}:{match[2]}"


def read_clock(executable,crop,last_seconds=None):
    """The match clock that two ways of reading agree on.

    On a small board a 5 easily turns into an 8 once the digits are made pure
    black and white, so without agreement the softer readings come first.
    """
    likely,valid,digits = {},{},0
    for rank,options in ((0,{"threshold":None}),(3,{}),(2,{"threshold":None,"green":True}),
                         (1,{"threshold":None,"height":60}),(4,{"threshold":150})):
        if rank==4 and likely:
            break
        text = read_text(executable,crop,"menit",**options)
        digits += sum(c.isdigit() for c in text)
        if rank==3 and digits<2:
            return None  # Not a clock; do not waste more readings on it.
        clock = parse_clock(text)
        if not clock:
            continue
        seconds = int(clock[:-3])*60+int(clock[-2:])
        near = last_seconds is not None and 0<=seconds-last_seconds<=180
        if sum(c.isdigit() for c in text)<4 and not near:
            continue
        valid.setdefault(clock,[]).append(rank)
        if near or last_seconds is None:
            likely.setdefault(clock,[]).append(rank)
            if len(likely[clock])==2:
                return clock
    votes = likely or valid
    return min(votes,key=lambda c:(-len(votes[c]),min(votes[c]))) if votes else None


class BoardReader:
    def __init__(self,executable):
        self.executable = executable
        self.last = {}
        self.pending = {}
        self.confirmed = {}
        self.templates = {}
        self.weights = np.load(DIGITS)["w"] if DIGITS.exists() else None
        self.clock = ClockReader()
        self.clocks_by_shape = 0
        self.names = {k:deque(maxlen=5) for k in ("nama_1","nama_2")}

    def vote_name(self,key,text):
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9 .'-]{1,22}",text) or not any(c.isalpha() for c in text):
            return None
        votes = self.names[key]
        corrected = text.translate(str.maketrans("10","IO"))
        if corrected in TEAM_CODES and corrected in votes:
            text = corrected
        text = next((v for v in votes if misread(text,v)),text)
        votes.append(text)
        counts = Counter(votes)
        # A short, clipped code must not win over a full observed abbreviation.
        if len(text)==2 and counts[text]<4:
            return None
        if counts[text]>=2 and (len(votes)<4 or counts[text]>len(votes)/2 or votes[-2]==text):
            return text
        return None

    def read_score(self,crop,known=None):
        """A score and how certain its shape is; agreeing OCR settles a doubt.

        known is the score of this team so far.
        """
        patches = digit_patches(crop)
        if not patches:
            return None,0.
        chances = [digit_chances(patch,self.weights) for patch in patches]
        if len(chances)==1:
            chances = [with_known(chances[0],known)]
        text = "".join(str(int(c.argmax())) for c in chances)
        sure = min(float(c.max()) for c in chances)
        if sure<.5 or len(text)==2 and text[0]=="0":
            return None,0.
        if sure<.8 and text in (read_text(self.executable,crop,"skor"),read_text(self.executable,crop,"skor",150)):
            sure = .8
        return int(text),sure

    def read_time(self,crop,last_seconds=None,waited=0.):
        """The match clock from its shape, with OCR for boards whose digits are not known yet."""
        # The shapes were learned with four digits, so OCR reads 100:00 and later.
        late = last_seconds is not None and last_seconds>=99*60
        seconds,sure,table = (None,False,None) if late else self.clock.read(crop,last_seconds,waited)
        if sure:
            self.clocks_by_shape += 1
            return f"{seconds//60:02d}:{seconds%60:02d}"
        if self.clocks_by_shape>=3 and not late:
            # These digits are known: this is a replay or a blurred moment, where OCR is slow and guesses.
            return None
        clock = read_clock(self.executable,crop,last_seconds)
        if clock and table is not None:
            read = int(clock[:-3])*60+int(clock[-2:])
            if read>=len(table) or table[read]<table.max()-4:
                return None
        return clock

    def read(self,crops,now,last_seconds=None,score=None,waited=0.):
        values = {}
        for key,crop in crops.items():
            ref = self.last.get(key)
            if not key.startswith("skor") and key!="menit" and ref is not None and key in self.confirmed:
                old,stamp = ref
                if old.shape==crop.shape and now-stamp<20 and cv2.absdiff(old,crop).mean()<9:
                    values[key] = self.confirmed[key]
                    continue
            digit = key.startswith("skor")
            if digit and crop.shape[1]>=10 and np.median(crop)<90:
                # Exclude a bright divider bleeding in from the team name.
                crop = crop.copy()
                for col in (0,1,-1,-2):
                    if (crop[:,col].min(axis=1)>120).mean()>.9:
                        crop[:,col] = 0
            by_shape = digit and self.weights is not None
            shape = digit_shape(crop) if digit and not by_shape else None
            match = (1 if narrow_one(crop) else match_digit(shape,self.templates)) if digit and not by_shape else None
            try:
                if by_shape:
                    known = score[int(key[-1])-1] if score else None
                    value,sure = self.read_score(crop,known)
                    before,earlier = self.pending.get(key) or (None,0.)
                    # The score itself still changes only after a second reading agrees.
                    clear = sure>=CLEAR and known is not None and value in (known,known+1)
                    if value is not None and (clear or value==before and (sure+earlier)/2>=.8):
                        self.confirmed[key] = values[key] = value
                        self.last[key] = crop,now
                    else:
                        self.confirmed.pop(key,None)
                    self.pending[key] = value,sure
                    continue
                if key=="menit":
                    values[key] = self.read_time(crop,last_seconds,waited)
                    continue
                text = str(match) if match is not None else read_text(self.executable,crop,key)
                if key.startswith("nama"):
                    # The colour strip beside the name reads as "POL |" or "POL. |".
                    text = unbroken(re.sub(r"^[^A-Z0-9]+|[^A-Z0-9]+$","",text))
                if key.startswith("nama") and len(text)<=4 and text not in TEAM_CODES and np.ptp(crop)>=40:
                    alt = read_text(self.executable,crop,key,175)
                    if alt in TEAM_CODES and (not text or text in alt or
                            (len(text)==3 and sum(a==b for a,b in zip(text,alt))>=2)):
                        text = alt
                    if text not in TEAM_CODES:
                        code = read_code(self.executable,crop)
                        if code in TEAM_CODES or (not text and len(code)>=3):
                            text = code
                    text = whole(text)
                if digit and not re.fullmatch(r"\d{1,2}",text):
                    text = read_text(self.executable,crop,key,150)
            except (OSError,subprocess.SubprocessError,cv2.error):
                text = ""
            if key=="menit":
                values[key] = None
                continue
            if digit:
                value = int(text) if re.fullmatch(r"\d{1,2}",text) else None
                confirmed = value is not None and self.pending.get(key)==value
            else:
                value = self.vote_name(key,text)
                confirmed = value is not None
            if confirmed:
                if digit and value<10 and shape is not None and match is None:
                    self.templates[value] = shape
                self.confirmed[key] = values[key] = value
                self.last[key] = crop,now
            else:
                self.confirmed.pop(key,None)
            self.pending[key] = value
        return values
