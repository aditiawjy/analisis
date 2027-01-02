"""Small local classifier: is the bright spot at this position a football?

Trained on hand-checked crops from several games. The model is a plain numpy
archive (RBF support vectors), so nothing is downloaded or executed.
"""
from functools import lru_cache
from math import hypot
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_name("models") / "bola.npz"
SURE = .25      # confident enough to override the boot rule
AT_FEET = .30   # boots look similar, so ask for a little more there
FOLLOW = -.15   # enough right where the ball is expected, when nothing there is clearer
REJECT = -.25   # below this the spot is something else
DOUBT = -.45    # from here on a spot deserves a second look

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
            # Stored in half precision to keep the file small.
            self.vectors,self.weights = data["vectors"].astype(np.float32),data["weights"]
            self.gamma,self.bias = float(data["gamma"]),float(data["bias"])
        self.squares = (self.vectors**2).sum(axis=1)
        self.reach = np.float32(self.gamma)*self.squares

    def scores(self,source,spots):
        """One score per (x, y)."""
        if not len(spots):
            return []
        return self.patch_scores([crop(source,x,y) for x,y in spots])

    def patch_scores(self,patches):
        values = (features(patches)-self.mean)/self.scale
        # exp(-gamma*distance^2) to all 13,751 examples, worked out in one block of memory.
        near = values@self.vectors.T
        near *= 2*self.gamma
        near -= self.reach
        near -= np.float32(self.gamma)*(values**2).sum(axis=1)[:,None]
        return (cv2.exp(near,near).reshape(near.shape)@self.weights-self.bias).tolist()

    def __call__(self,source,x,y):
        return self.scores(source,[(x,y)])[0]

    def filter(self,source,options,hints=(),cache=None):
        """Drop spots that are not balls and strengthen those that clearly are."""
        options,hints = list(options),list(hints)
        spots = [(x,y) for x,y,*_ in options]+hints
        values = self.scores(source,spots)
        if cache is not None:
            cache.update(zip(spots,values))
        kept = [(x,y,max(score,.85) if value>=SURE else score)
                for (x,y,score),value in zip(options,values) if value>=REJECT]
        for (x,y),value in zip(hints,values[len(options):]):
            if value>=SURE and not any(abs(x-a)<5 and abs(y-b)<5 for a,b,_ in kept):
                kept.append((x,y,.85))
        return kept

    def second_look(self,source,spots,values,limit=6,rows=()):
        """The clearest ball among the doubtful spots, or None.

        The brightest pixel is often one beside the middle of the ball, and that
        alone can turn a clear ball into a doubtful one. So look around it too.
        """
        doubtful = sorted(((value,spot) for value,spot in zip(values,spots) if value>=DOUBT),reverse=True)[:limit]
        around = [(x+u,y+v) for _,(x,y) in doubtful for u,v in ((1,0),(-1,0),(0,1),(0,-1))]
        best = max(zip(self.scores(source,around),around),default=None)
        if not best or best[0]<AT_FEET:
            return None
        # A boot can pass for a ball at one size, so beside a foot a closer view has to agree.
        x,y = best[1]
        foot = any(abs(x-a)<=max(.85*w,.52*h)+1 and .24*h-1<=y-b<=.66*h+1 for a,b,w,h,*_ in rows)
        if foot and self.patch_scores([crop(source,x,y,.8)])[0]<AT_FEET+.15:
            return None
        return best

    def at_feet(self,source,rows,limit=36):
        """A dribbled ball touches the boot, so look for its shape around the feet."""
        h,w = source.shape[:2]
        sx,sy = w/640,h/360
        if not len(rows):
            return []
        # Native channel minima avoid a full RGB numpy reduction per frame.
        red,green,blue = cv2.split(source)
        white = cv2.GaussianBlur(cv2.min(cv2.min(red,green),blue),(3,3),0)
        groups = []
        for x,y,pw,ph,_ in rows:
            reach = max(.85*pw,.52*ph)
            left,right = max(0,round((x-reach)*sx)),min(w,round((x+reach)*sx))
            top,bottom = max(0,round((y+.24*ph)*sy)),min(h,round((y+.66*ph)*sy))
            area = white[top:bottom,left:right]
            if min(area.shape[:2],default=0)<5 or not 45<y+.46*ph<318:
                continue
            peaks = (area==cv2.dilate(area,np.ones((5,5),np.uint8)))&(area>np.median(area)+38)&(area>105)
            found = sorted(((int(area[v,u]),u,v) for v,u in np.argwhere(peaks)),reverse=True)[:4]
            if found:
                groups.append([((left+u)/sx,(top+v)/sy) for _,u,v in found])
        # Give every detected player a first look before spending extra slots
        # on additional highlights around the same boots.
        spots = [g[k] for k in range(4) for g in groups if k<len(g)][:limit]
        values = self.scores(source,spots)
        best = max(zip(values,spots),default=None)
        if best and best[0]<AT_FEET:
            best = self.second_look(source,spots,values,rows=rows)
        return [(*best[1],.85)] if best else []

    def near_track(self,source,center):
        """Recheck small, low-contrast highlights around the moving ball."""
        h,w = source.shape[:2]
        sx,sy = w/640,h/360
        x,y = center
        left,right = max(0,round((x-26)*sx)),min(w,round((x+26)*sx))
        top,bottom = max(0,round((y-21)*sy)),min(h,round((y+21)*sy))
        if right-left<11 or bottom-top<11:
            return []
        low = source[top:bottom,left:right].min(axis=2)
        white = cv2.GaussianBlur(low,(3,3),0)
        lift = cv2.subtract(white,cv2.medianBlur(white,11))
        mask = (lift>=18)&(white>=90)&(lift==cv2.dilate(lift,np.ones((5,5),np.uint8)))
        peaks = sorted(((int(lift[v,u]),(left+u)/sx,(top+v)/sy)
                        for v,u in np.argwhere(mask)),reverse=True)[:12]
        spots = [(a,b) for _,a,b in peaks if 9<a<631 and 45<b<340
                 and not (b>316 and (a<180 or a>460))]
        # A white boot beside the ball can shift the brightness maximum.
        # Refine ambiguous peaks locally while keeping the classifier threshold.
        values = self.scores(source,spots)
        found = [(a,b,.82) for (a,b),score in zip(spots,values) if score>=AT_FEET]
        if found:
            return found
        far = sorted((hypot(a-x,b-y),a,b) for a,b in spots if hypot(a-x,b-y)<=(24 if b<145 else 12))[:5]
        if far and hasattr(self,"vectors"):
            scores = self.patch_scores([crop(source,a,b,.67) for _,a,b in far])
            found = [(a,b,.82) for (_,a,b),score in zip(far,scores) if score>=AT_FEET+.15]
            if found:
                return found
        nearby = sorted((hypot(a-x,b-y),a,b) for (a,b),score in zip(spots,values)
                        if score>=REJECT and hypot(a-x,b-y)<=16)[:3]
        offsets = [(a+u,b+v) for _,a,b in nearby for u,v in ((1,0),(-1,0),(0,1),(0,-1))]
        best = max(zip(self.scores(source,offsets),offsets),default=None)
        if best and best[0]>=AT_FEET:
            return [(*best[1],.81)]
        # Against a boot or in a shadow the shape is only half there. The place
        # speaks for the ball then, so less will do than anywhere else.
        return [(a,b,.81) for (a,b),score in zip(spots,values) if score>=FOLLOW]

    def bright_spots(self,source,limit=140):
        """The small bright spots of a picture with their scores; needs no players, so it can be done beforehand."""
        spots = small_spots(source)[:limit]
        return spots,self.scores(source,spots)

    def sweep(self,source,limit=140,rows=(),known=None):
        """Look over the whole pitch for a ball far from any player. known: its bright_spots()."""
        spots,values = known or self.bright_spots(source,limit)
        found = sorted(((value,x,y) for value,(x,y) in zip(values,spots)
                        if value>=AT_FEET),reverse=True)
        if not found:
            clear = self.second_look(source,spots,values,rows=rows)
            found = [(clear[0],*clear[1])] if clear else []
        if not found and hasattr(self,"vectors"):
            # Recheck distant tiny highlights at a larger scale. Keep the
            # same shape classifier and require extra confidence at this scale.
            far = [(x,y) for x,y in spots if 50<y<145 and not (x<165 and y<80)][:10]
            if far:
                enlarged = self.patch_scores([crop(source,x,y,.67) for x,y in far])
                found = sorted(((score,x,y) for score,(x,y) in zip(enlarged,far)
                                if score>=AT_FEET+.15),reverse=True)
        kept = []
        for _,x,y in found:
            if len(kept)<3 and all(abs(x-a)>=5 or abs(y-b)>=5 for a,b,_ in kept):
                kept.append((x,y,.85))
        return kept


def small_spots(source):
    """Small bright peaks on grass, brightest first, in 640x360 coordinates."""
    h,w = source.shape[:2]
    sx,sy = w/640,h/360
    red,green,blue = cv2.split(source)
    sides = cv2.max(red,blue)
    low = cv2.min(cv2.min(red,green),blue)
    # The surroundings change slowly, so half the size is enough for them.
    half = w//2,h//2
    around = cv2.resize(cv2.medianBlur(cv2.resize(low,half,interpolation=cv2.INTER_AREA),11),(w,h))
    lift = cv2.subtract(cv2.GaussianBlur(low,(3,3),0),around)
    grass = cv2.threshold(cv2.resize(cv2.subtract(green,sides),half,interpolation=cv2.INTER_AREA),10,255,cv2.THRESH_BINARY)[1]
    grass = cv2.resize(cv2.blur(grass,(13,13)),(w,h))
    peaks = cv2.compare(lift,cv2.max(cv2.dilate(lift,np.ones((5,5),np.uint8)),23),cv2.CMP_GE)
    stop = round(145*sy)
    # A two-pixel ball nearly vanishes after smoothing. Retain small peaks
    # with a light centre, still subject to the grass, line and shape tests.
    faint = lift[:stop]
    local = cv2.dilate(faint,np.ones((5,5),np.uint8))
    peaks[:stop][(faint>=15)&(faint==local)&(low[:stop]>=110)] = 255
    v,u = np.nonzero(cv2.bitwise_and(peaks,cv2.compare(grass,115,cv2.CMP_GT)))
    lift = lift.astype(np.float32)
    inside = (v>45*sy)&(v<345*sy)&(u>8)&(u<w-9)&(v>8)&(v<h-9)
    # The two player name panels in the bottom corners.
    inside &= ~((v>316*sy)&((u<180*sx)|(u>460*sx)))
    v,u = v[inside],u[inside]
    # A line stays bright on two opposite sides, a ball does not.
    reach = 7
    half = lift[v,u]/2
    line = np.zeros(len(v),bool)
    for a,b in ((0,reach),(reach,0),(5,5),(5,-5),(3,6),(6,3),(3,-6),(6,-3)):
        line |= (lift[v+a,u+b]>half)&(lift[v-a,u-b]>half)
    v,u = v[~line],u[~line]
    order = np.argsort(-lift[v,u],kind="stable")
    return [(float(u[i]/sx),float(v[i]/sy)) for i in order]


@lru_cache(maxsize=1)
def load():
    """The checker, or None when the model file is missing or unreadable."""
    try:
        return BallCheck()
    except FileNotFoundError as error:
        print(f"Pemeriksa bola tidak aktif: {error}",flush=True)
    except Exception as error:      # a damaged file fails in many ways, and players can be found without it
        print(f"Pemeriksa bola tidak aktif, {MODEL.name} rusak ({error}). "
              f"Pulihkan dengan: git checkout -- models/{MODEL.name}, lalu buka ulang aplikasi.",flush=True)
    return None
