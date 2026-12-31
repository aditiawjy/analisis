"""Read the match clock from the shape of its digits, only a few pixels high on a small video."""
from itertools import product
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("model_jam.npz")
ROWS,COLS = 12,10
SURE = .55          # share of the chances that the best time needs, with the times CLOSE to it
CLOSE = 9           # seconds; a last digit that may be a 3 or an 8 does no harm
CLOCK = -3.         # the four digits together are at least this likely, or it is no clock
UNLIKELY = .05      # weight of a time that does not follow the known one
ROOM,LATER,PACE = 185,20,8      # seconds of the match that may have passed, and for every second after a longer wait
SHORT = 2.55        # 4:29 is no wider than this, in heights
OPEN,HALF,BETTER = .5,.75,.35   # ink between 4 and 2: surely a colon, or maybe when three digits also fit this much better
ALONE = -1.5        # its three digits together are at least this likely
GAPS = .55,.95      # widest empty stretch within the text, in heights: the longer one only when a faint colon was not seen


def _plans(digits):
    """Ways to share the width of the text: a 1 and the colon are narrower, by an amount that differs per font."""
    first = digits-2
    for ones in product((0,1),repeat=digits):
        for narrow,colon in product((.45,.62,.8,1.) if any(ones) else (1.,),(.35,.5,.68)):
            wide = [narrow if one else 1. for one in ones]
            edge = np.cumsum([0,*wide[:first],colon,*wide[first:]])
            yield (ones,[(edge[k]+edge[k+1])/2/edge[-1] for k in range(digits+1) if k!=first],1/edge[-1],
                   edge[first:first+2]/edge[-1])


ONES,CENTRE,PITCH,_ = (np.array(part) for part in zip(*_plans(4)))
TIMES = np.array([(m//10,m%10,s//10,s%10) for m in range(100) for s in range(60)])
EARLY = [np.array(part) for part in zip(*_plans(3))]    # the first ten minutes on a board without a leading 0


def clock_ink(rgb):
    """How much each pixel differs from the background towards the colour of the text, or None."""
    a = rgb.astype(np.float32)
    away = a-np.median(a.reshape(-1,3),axis=0)
    h,w = a.shape[:2]
    middle = away[h//5:h-h//5,w//6:w-w//6]
    far = np.linalg.norm(middle,axis=2)
    top = np.percentile(far,97)
    if top<45:
        return None
    colour = np.median(middle[far>.7*top],axis=0)
    return np.clip(away@(colour/max(1e-6,np.linalg.norm(colour)))/top,0,1.2)


def _run(line,start,step,gap):
    """The last inked place from start on, without crossing an empty stretch longer than gap."""
    last = x = start
    while 0<=x<len(line) and abs(x-last)<=gap:
        if line[x]:
            last = x
        x += step
    return last


def clock_box(ink,gap=GAPS[0]):
    """Left, right, top and bottom of the text, or None when it cannot be a clock."""
    on = cv2.resize(ink,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)>.42
    height,width = on.shape
    rows = on[:,width//6:width-width//6].mean(axis=1)>.04
    top = bottom = height//2
    while top>0 and rows[top-1]:
        top -= 1
    while bottom<height-1 and rows[bottom+1]:
        bottom += 1
    bottom += 1
    tall = bottom-top
    if not .3*height<=tall<=.97*height:
        return None
    cols = on[top:bottom].mean(axis=0)>.1
    left,right = _run(cols,width//2,-1,gap*tall),_run(cols,width//2,1,gap*tall)+1
    # A strip of the picture beside the board is not a part of the text.
    for side in (0,1):
        if (left==0,right==width)[side]:
            line = cols[::-1] if side else cols
            empty = np.flatnonzero(~line)
            if len(empty) and empty[0]<=.12*width:
                inked = np.flatnonzero(line[empty[0]:])
                start = int(empty[0]+inked[0]) if len(inked) else width
                left,right = (left,width-start) if side else (start,right)
    if not 1.5*tall<=right-left<=7*tall:
        return None
    return left/4,right/4,top/4,bottom/4


def clock_windows(ink,box,centre=CENTRE,pitch=PITCH):
    """The digits cut out under every plan, one row per window."""
    left,right,top,bottom = box
    across = (np.arange(COLS)+.5)/COLS-.5
    xs = left+(right-left)*(centre[:,:,None]+1.2*pitch[:,None,None]*across)-.5
    ys = top+(bottom-top)*((np.arange(ROWS)+.5)/ROWS*1.1-.05)-.5
    xs = np.repeat(xs.reshape(1,-1),ROWS,axis=0).astype(np.float32)
    ys = np.repeat(ys[:,None],xs.shape[1],axis=1).astype(np.float32)
    cut = cv2.remap(ink.astype(np.float32),xs,ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    digits = centre.shape[1]
    return cut.reshape(ROWS,len(pitch),digits,COLS).transpose(1,2,0,3).reshape(len(pitch)*digits,-1)


def stroke(ink,box,gap):
    """How much ink the fullest column has halfway up between two digits: a colon leaves that open, a 1 does not."""
    left,right,top,bottom = box
    big = cv2.resize(ink,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
    a,b = ((left+(right-left)*x)*4 for x in gap)
    tall = 4*(bottom-top)
    middle = big[round(4*top+.38*tall):round(4*top+.62*tall),max(0,round(a-2)):round(b+2)]
    return float(middle.mean(axis=0).max()) if middle.size else 1.


def digit_table(windows,model):
    """Chance of 0 to 9, and of no digit at all, for each window."""
    x = (windows-windows.mean(axis=1,keepdims=True))/np.maximum(.12,windows.std(axis=1,keepdims=True))
    z = np.maximum(0,x@model["a"]+model["b"])@model["c"]+model["d"]
    p = np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


class ClockReader:
    def __init__(self,path=MODEL):
        self.model = dict(np.load(path)) if Path(path).exists() else None

    def table(self,rgb):
        """Log-chance of every second from 0:00 to 99:59, or None when nothing looks like a clock."""
        if self.model is None or min(rgb.shape[:2])<6:
            return None
        ink = clock_ink(rgb)
        table = tried = None
        for gap in GAPS if ink is not None else ():
            box = clock_box(ink,gap)
            if box and box!=tried:
                table,tried = self._read(ink,box),box
                if table is not None and table.max()>=CLOCK:
                    break
        return table

    def _read(self,ink,box):
        wide = (box[1]-box[0])/(box[3]-box[2])
        full = self._chances(ink,box,ONES,CENTRE,PITCH,TIMES).max(axis=0)
        if wide<=SHORT:
            ones,centre,pitch,gap = EARLY
            found = self._chances(ink,box,ones,centre,pitch,TIMES[:600,1:])
            best = int(found.max(axis=1).argmax())
            fits,inked = found[best].max(),stroke(ink,box,gap[best])
            if fits>=ALONE and (inked<OPEN or inked<HALF and fits>=full.max()+BETTER):
                table = np.full(len(TIMES),-30.)
                table[:600] = found.max(axis=0)
                return table
        return full if wide>=2.2 else None

    def _chances(self,ink,box,ones,centre,pitch,times):
        """Log-chance of each time under each plan."""
        windows = clock_windows(ink,box,centre,pitch)
        chances = np.log(digit_table(windows,self.model)[:,:10]+1e-5).reshape(len(pitch),-1,10)
        chances[ones[:,:,None].astype(bool)!=(np.arange(10)==1)] = -1e3
        return sum(chances[:,k][:,times[:,k]] for k in range(times.shape[1]))

    def read(self,rgb,last_seconds=None,waited=0.):
        """(seconds, whether that is sure, table). Seconds is None when it is no clock.

        waited: seconds since last_seconds was read. BEL - POL, 31 December 2026: after a long
        replay the right time was too far on to be likely, and the clock stayed away for a minute.
        """
        table = self.table(rgb)
        if table is None or table.max()<CLOCK:
            return None,False,None
        likely = table
        if last_seconds is not None:
            likely = table+np.log(UNLIKELY)
            first = max(0,int(last_seconds)-5)
            room = ROOM+int(PACE*max(0.,waited-LATER))
            likely[first:first+room] = table[first:first+room]
        best = int(likely.argmax())
        chance = np.exp(likely-likely[best])
        share = chance[max(0,best-CLOSE):best+CLOSE+1].sum()/chance.sum()
        return best,bool(share>SURE and table[best]>CLOCK),table
