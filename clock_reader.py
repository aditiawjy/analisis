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


def _plans():
    """Ways to share the width of the text: a 1 and the colon are narrower, by an amount that differs per font."""
    for ones in product((0,1),repeat=4):
        for narrow,colon in product((.45,.62,.8,1.) if any(ones) else (1.,),(.35,.5,.68)):
            a,b,c,d = (narrow if one else 1. for one in ones)
            edge = np.cumsum([0,a,b,colon,c,d])
            yield ones,[(edge[k]+edge[k+1])/2/edge[-1] for k in (0,1,3,4)],1/edge[-1]


ONES,CENTRE,PITCH = (np.array(part) for part in zip(*_plans()))
TIMES = np.array([(m//10,m%10,s//10,s%10) for m in range(100) for s in range(60)])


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


def clock_box(ink):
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
    left,right = _run(cols,width//2,-1,.55*tall),_run(cols,width//2,1,.55*tall)+1
    # A strip of the picture beside the board is not a part of the text.
    for side in (0,1):
        if (left==0,right==width)[side]:
            line = cols[::-1] if side else cols
            empty = np.flatnonzero(~line)
            if len(empty) and empty[0]<=.12*width:
                inked = np.flatnonzero(line[empty[0]:])
                start = int(empty[0]+inked[0]) if len(inked) else width
                left,right = (left,width-start) if side else (start,right)
    if not 2.2*tall<=right-left<=7*tall:
        return None
    return left/4,right/4,top/4,bottom/4


def clock_windows(ink,box):
    """The four digits cut out under every plan, one row per window."""
    left,right,top,bottom = box
    across = (np.arange(COLS)+.5)/COLS-.5
    xs = left+(right-left)*(CENTRE[:,:,None]+1.2*PITCH[:,None,None]*across)-.5
    ys = top+(bottom-top)*((np.arange(ROWS)+.5)/ROWS*1.1-.05)-.5
    xs = np.repeat(xs.reshape(1,-1),ROWS,axis=0).astype(np.float32)
    ys = np.repeat(ys[:,None],xs.shape[1],axis=1).astype(np.float32)
    cut = cv2.remap(ink.astype(np.float32),xs,ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return cut.reshape(ROWS,len(PITCH),4,COLS).transpose(1,2,0,3).reshape(len(PITCH)*4,-1)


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
        box = clock_box(ink) if ink is not None else None
        if box is None:
            return None
        chances = np.log(digit_table(clock_windows(ink,box),self.model)[:,:10]+1e-5).reshape(len(PITCH),4,10)
        chances[ONES[:,:,None].astype(bool)!=(np.arange(10)==1)] = -1e3
        return sum(chances[:,k][:,TIMES[:,k]] for k in range(4)).max(axis=0)

    def read(self,rgb,last_seconds=None):
        """(seconds, whether that is sure, table). Seconds is None when it is no clock."""
        table = self.table(rgb)
        if table is None or table.max()<CLOCK:
            return None,False,None
        likely = table
        if last_seconds is not None:
            likely = table+np.log(UNLIKELY)
            first = max(0,int(last_seconds)-5)
            likely[first:first+185] = table[first:first+185]
        best = int(likely.argmax())
        chance = np.exp(likely-likely[best])
        share = chance[max(0,best-CLOSE):best+CLOSE+1].sum()/chance.sum()
        return best,bool(share>SURE and table[best]>CLOCK),table
