"""Distinguish shared shirts only with repeated, independent kit evidence."""
from collections import Counter
import cv2
import numpy as np


def detail(image, point, size):
    x,y = point
    w,h = size
    sy,sx = image.shape[0]/360,image.shape[1]/640
    def patch(top,bottom,width):
        return image[max(0,round((y+top*h)*sy)):round((y+bottom*h)*sy),
                     max(0,round((x-width*w)*sx)):round((x+width*w)*sx)]
    shorts = patch(.015,.205,.26)
    sleeves = patch(-.32,-.075,.42)
    if shorts.size<12 or not sleeves.size:
        return None
    r,g,b = cv2.split(shorts.astype(np.int16))
    low,high = np.minimum(r,np.minimum(g,b)),np.maximum(r,np.maximum(g,b))
    pale = ((low>=130)&(high-low<65)).mean()
    white_trim = cv2.countNonZero(cv2.inRange(sleeves,(145,145,145),(255,255,255)))/(sleeves.size/3)
    if pale>=.38 or (pale>=.19 and white_trim>=.13):
        return "Putih"
    if pale>.1:
        return None
    # Exclude ordinary turf between the legs. Green cloth has a blue
    # component or is darker than the neighbouring turf.
    green = (g>r+9)&(g>b+3)&(b>=r-4)&(g<146)
    if green.mean()>=.35:
        return "Hijau"
    if (high<87).mean()>=.46:
        return "Gelap"
    if ((b>g+14)&(b>r+16)).mean()>=.38:
        return "Biru"
    if ((r>g+20)&(r>b+20)).mean()>=.4:
        return "Merah"
    return None


def sock_color(image,point,size):
    """Use contrasting sock pixels only when the shorts cannot separate teams."""
    x,y = point
    w,h = size
    sy,sx = image.shape[0]/360,image.shape[1]/640
    if h*sy<24:
        return None
    patch = image[round((y+.26*h)*sy):round((y+.405*h)*sy),
                  max(0,round((x-.33*w)*sx)):round((x+.33*w)*sx)]
    if patch.size<24:
        return None
    r,g,b = cv2.split(patch.astype(np.int16))
    pale = np.minimum(np.minimum(r,g),b)>157
    dark = np.maximum(np.maximum(r,g),b)<74
    if pale.mean()>=.26 and dark.mean()<.10:
        return "Kaki putih"
    if dark.mean()>=.26 and pale.mean()<.10:
        return "Kaki gelap"
    return None


class SharedKit:
    def __init__(self):
        self.memory = {}
        self.generation = None
        self.pending = {}
        self.mode = None

    def separate(self,points,body,image,teams,now):
        fixed = len(teams)==2 and all("/" in t for t in teams)
        if (teams and not fixed) or not points:
            return points
        counts = Counter(c for c,x,y in points)
        base = teams[0].split("/")[0] if fixed else counts.most_common(1)[0][0]
        if not fixed and (counts[base]<5 or max((n for c,n in counts.items() if c!=base),default=0)>=3):
            return points
        if self.generation!=body.generation:
            self.generation = body.generation
            self.memory.clear()
            self.pending.clear()
        self.memory = {k:v for k,v in self.memory.items() if now-v[1]<=.4}
        self.pending = {k:v for k,v in self.pending.items() if now-v[1]<=.25}
        groups = Counter()
        result = []
        socks = fixed and all("/Kaki " in t for t in teams)
        if not fixed:
            raw = {(x,y):detail(image,(x,y),body.sizes[x,y]) for c,x,y in points
                   if c==base and (x,y) in body.sizes}
            known = Counter(label for label in raw.values() if label)
            if len(known)==1 and sum(known.values())>=6:
                hem = {pt:sock_color(image,pt,body.sizes[pt]) for pt,label in raw.items() if label}
                votes = Counter(hem.values())
                if min(votes["Kaki putih"],votes["Kaki gelap"])>=3:
                    raw = hem
                    socks = True
        mode = (base,socks)
        if self.mode!=mode:
            self.memory.clear()
            self.pending.clear()
            self.mode = mode
        for color,x,y in points:
            if color!=base or (x,y) not in body.sizes:
                continue
            identity = body.ids.get((x,y))
            if fixed:
                label = (sock_color if socks else detail)(image,(x,y),body.sizes[x,y])
                if label and base+"/"+label not in teams:
                    continue
            else:
                label = raw.get((x,y))
            if identity is not None:
                prior = self.memory.get(identity)
                if label and prior and prior[0]!=label:
                    # A single occluded shorts patch must not swap both teams.
                    if self.pending.get(identity,(None,))[0]!=label:
                        self.pending[identity] = label,now
                        continue
                self.pending.pop(identity,None)
                if label:
                    self.memory[identity] = label,now
                elif prior:
                    label = prior[0]
            if label:
                name = base+"/"+label
                groups[name] += 1
                result.append((name,x,y))
        if fixed:
            return [p for p in result if p[0] in teams]
        best = groups.most_common(2)
        if len(best)<2 or best[1][1]<2 or sum(n for _,n in best)<.65*counts[base]:
            return points
        return [p for p in result if p[0] in dict(best)]
