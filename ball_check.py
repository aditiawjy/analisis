"""Small local classifier: is the bright spot at this position a football?

Trained on hand-checked crops from two games. The model is a plain numpy
archive (RBF support vectors), so nothing is downloaded or executed.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("models") / "bola.npz"
SURE = .25      # confident enough to override the boot rule
AT_FEET = .45   # boots look similar, so ask for more there
REJECT = -.25   # below this the spot is something else

_hog = cv2.HOGDescriptor((24,24),(12,12),(6,6),(6,6),9)
_yy,_xx = np.mgrid[-11.5:12,-11.5:12]
_radius,_angle = np.hypot(_xx,_yy),np.arctan2(_yy,_xx)
_rings = [(_radius>=a)&(_radius<b) for a,b in ((0,1.6),(1.6,3),(3,4.5),(4.5,6),(6,8),(8,11.5))]
_sectors = [(_radius>=a)&(_radius<b)&(_angle>=-np.pi+q*np.pi/4)&(_angle<-np.pi+(q+1)*np.pi/4)
            for a,b in ((3.5,6),(6,11)) for q in range(8)]
_rings = [np.flatnonzero(ring) for ring in _rings]
_sectors = [np.flatnonzero(sector) for sector in _sectors]


def crop(source,x,y,zoom=1.):
    """24x24 pixels around (x, y), given in 640x360 coordinates."""
    h,w = source.shape[:2]
    step = w/640/1.25*zoom
    matrix = np.float32([[step,0,x*w/640-11.5*step],[0,step,y*h/360-11.5*step]])
    return cv2.warpAffine(source,matrix,(24,24),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def features(patches):
    """Whiteness and grass around the centre, plus edges. RGB or BGR.

    One row per patch; many patches together cost little more than one.
    """
    patches = np.asarray(patches)
    n = len(patches)
    red,green,blue = np.moveaxis(patches.reshape(n,-1,3).astype(np.float32),2,0)
    sides = np.maximum(red,blue)
    white = np.minimum(np.minimum(red,green),blue)
    ranked = np.sort(white,axis=1)
    middle = (ranked[:,287]+ranked[:,288])/2
    # Position 569.25 of 0..575 is the 99th percentile.
    contrast = np.maximum(30.,.75*ranked[:,569]+.25*ranked[:,570]-middle)
    white = (white-middle[:,None])/contrast[:,None]
    grass = (green-sides)/np.maximum(np.maximum(sides,green),25)
    values = []
    for ring in _rings:
        for part,extreme in ((white[:,ring],np.max),(grass[:,ring],np.min)):
            values += [part.mean(axis=1),extreme(part,axis=1),part.std(axis=1)]
    values += [contrast/100,green.mean(axis=1)/255]
    for sector in _sectors:
        values += [white[:,sector].mean(axis=1),grass[:,sector].mean(axis=1)]
    edges = [_hog.compute(np.ascontiguousarray(patch[:,:,1])).ravel() for patch in patches]
    return np.concatenate([np.stack(values,axis=1).astype(np.float32),np.stack(edges)],axis=1)


class BallCheck:
    def __init__(self,path=MODEL):
        with np.load(path,allow_pickle=False) as data:
            self.mean,self.scale = data["mean"],data["scale"]
            self.vectors,self.weights = data["vectors"],data["weights"]
            self.gamma,self.bias = float(data["gamma"]),float(data["bias"])
        self.squares = (self.vectors**2).sum(axis=1)

    def scores(self,source,spots):
        """One score per (x, y)."""
        if not len(spots):
            return []
        values = (features([crop(source,x,y) for x,y in spots])-self.mean)/self.scale
        distance = self.squares-2*(values@self.vectors.T)+(values**2).sum(axis=1)[:,None]
        return (np.exp(-self.gamma*distance)@self.weights-self.bias).tolist()

    def __call__(self,source,x,y):
        return self.scores(source,[(x,y)])[0]

    def filter(self,source,options,hints=()):
        """Drop spots that are not balls and strengthen those that clearly are."""
        options,hints = list(options),list(hints)
        values = self.scores(source,[(x,y) for x,y,*_ in options]+hints)
        kept = [(x,y,max(score,.85) if value>=SURE else score)
                for (x,y,score),value in zip(options,values) if value>=REJECT]
        for (x,y),value in zip(hints,values[len(options):]):
            if value>=SURE and not any(abs(x-a)<5 and abs(y-b)<5 for a,b,_ in kept):
                kept.append((x,y,.85))
        return kept

    def at_feet(self,source,rows,limit=36):
        """A dribbled ball touches the boot, so look for its shape around the feet."""
        h,w = source.shape[:2]
        sx,sy = w/640,h/360
        white = cv2.GaussianBlur(source.min(axis=2),(3,3),0)
        spots = []
        for x,y,pw,ph,_ in rows:
            reach = max(.75*pw,.42*ph)
            left,right = max(0,round((x-reach)*sx)),min(w,round((x+reach)*sx))
            top,bottom = max(0,round((y+.24*ph)*sy)),min(h,round((y+.60*ph)*sy))
            area = white[top:bottom,left:right]
            if min(area.shape[:2],default=0)<5 or not 45<y+.46*ph<318:
                continue
            peaks = (area==cv2.dilate(area,np.ones((5,5),np.uint8)))&(area>np.median(area)+38)&(area>105)
            found = sorted(((int(area[v,u]),u,v) for v,u in np.argwhere(peaks)),reverse=True)[:4]
            spots += [((left+u)/sx,(top+v)/sy) for _,u,v in found]
        spots = spots[:limit]
        best = max(((value,x,y) for value,(x,y) in zip(self.scores(source,spots),spots)),default=None)
        return [(best[1],best[2],.85)] if best and best[0]>=AT_FEET else []


@lru_cache(maxsize=1)
def load():
    """The checker, or None when the model file is missing or unreadable."""
    try:
        return BallCheck()
    except (OSError,KeyError,ValueError) as error:
        print(f"Pemeriksa bola tidak aktif: {error}",flush=True)
        return None
