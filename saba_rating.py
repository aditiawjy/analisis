"""Per-match SABA estimates. Only enabled for a user-selected SABA match."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from math import hypot
from pathlib import Path
import cv2
import numpy as np
from ball_check import BallCheck

from defense_windows import METRICS
from player_form import WORDS, WORTH


def extra_contacts(check,anchor,frames,end):
    """Analyse only the gaps, with all positions mapped to the first camera view."""
    start,rgb,point,feet,view,way = anchor
    ref = cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(640,360))
    corners = cv2.goodFeaturesToTrack(ref,100,.015,14)
    if corners is None or len(corners)<10:
        return []
    # Track shirts above the feet, so a moving ball cannot drag the foot along.
    shirts = np.float32([(x,y-10) for _,x,y in feet]).reshape(-1,1,2)
    seeds = np.concatenate((corners,shirts))
    tracker = BlockTracker()
    players = [(i,*p) for i,x,y in feet if (p:=view.ground(x,y))]
    tracker.observe(start,view.ground(*point),players,way)
    center = point
    for t,bgr in frames:
        image = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        gray = cv2.resize(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),(640,360))
        moved,ok,err = cv2.calcOpticalFlowPyrLK(ref,gray,seeds,None,winSize=(17,17),maxLevel=2)
        good = (ok.ravel()==1)&(err.ravel()<22)
        stable = good[:len(corners)]
        if stable.sum()<10:
            return []
        matrix,inliers = cv2.estimateAffinePartial2D(moved[:len(corners)][stable],corners[stable],
                                                    ransacReprojThreshold=2)
        if matrix is None or inliers.sum()<max(8,.45*stable.sum()):
            return []
        candidates = check.near_track(image,center)
        strong = [(x,y) for x,y,score in candidates if score>=.82]
        if not strong or any(hypot(x-strong[0][0],y-strong[0][1])>3 for x,y in strong):
            return []
        center = strong[0]
        ball = view.ground(*(matrix @ (*center,1)))
        if ball is None:
            return []
        nearby = []
        for k,(team,x,y) in enumerate(feet,len(corners)):
            original = view.ground(x,y)
            if not original or hypot(original[0]-ball[0],original[1]-ball[1])>5:
                continue
            if not good[k]:
                return []
            u,v = moved[k,0]
            foot = view.ground(*(matrix @ (u,v+10,1)))
            if not foot or hypot(foot[0]-original[0],foot[1]-original[1])>1+12*(t-start):
                return []
            nearby.append((team,*foot))
        tracker.observe(t,ball,nearby,way)
        if tracker.pending:
            return list(tracker.pending)
    if end[1] is not None:
        tracker.observe(end[0],end[1],players,way)
    return list(tracker.pending)


class ExtraAnalysis:
    """Workers only read snapshots. The monitor owns OCR, shot results and ratings."""
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="saba-blok")
        self.jobs = deque()
        self.anchor = self.owner = self.check = None

    def clear(self):
        self.anchor = self.owner = None
        while self.jobs:
            self.jobs.popleft().cancel()

    def close(self):
        self.clear()
        self.pool.shutdown(wait=True,cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def analyse(self,anchor,frames,end):
        if self.check is None:
            self.check = BallCheck()
        return extra_contacts(self.check,anchor,frames,end)

    def observe(self,p,now,rgb,frames):
        way = p.sure_direction()
        if not p.form.saba_active or p.paused or p.tracker.offline or not way:
            self.clear()
            return
        owner = p.saba_blocks,way
        if self.owner != owner:
            self.clear()
            self.owner = owner
        while self.jobs and self.jobs[0].done():
            job = self.jobs.popleft()
            try:
                contacts = job.result()
            except (cv2.error,OSError,ValueError) as exc:
                print(f"Analisis gambar tambahan SABA gagal: {exc}")
                continue
            p.accept_extra_contacts(now,contacts)
        body = p.tracker.body
        view = getattr(getattr(body,"pitch",None),"view",None)
        ball = getattr(body,"ball",None)
        previous,self.anchor = self.anchor,None
        if not view or getattr(ball,"discontinuity",False):
            return
        point = ball.point if getattr(ball,"measured",False) else None
        ground = view.ground(*point) if point is not None else None
        if ground and min(ground[0],105-ground[0])<=30:
            feet = tuple(p.tracker.feet())
            if feet:
                self.anchor = now,rgb,tuple(point),feet,view,way
        if (previous and frames and 0<now-previous[0]<=.45 and len(self.jobs)<3
                and (ground or len(frames)>=2)
                and previous[0]<frames[0][0] and frames[-1][0]<now):
            self.jobs.append(self.pool.submit(self.analyse,previous,frames,(now,ground)))


class BlockTracker:
    def __init__(self):
        self.frames = deque(maxlen=3)
        self.pending = deque(maxlen=24)

    def resolve(self,now,form,shots):
        # Name plates and the shot verdict arrive after the camera frames.
        while self.pending and now-self.pending[0][1] >= .6:
            start,t,end,key,kind = self.pending.popleft()
            squad = form.squad("b" if key=="a" else "a")
            if squad is None:
                continue
            who = form.holder(t,squad)
            if who is None or form.holder(start,squad)!=who or form.holder(end,squad)!=who:
                continue
            if not any(q==squad and i==who and 0 <= t-at <= 2 for at,q,i in form.changes):
                continue
            stamps = [stamp for stamp,team,_ in shots if team==key and 0 <= t-stamp <= 1.6]
            if len(stamps)==1:
                form.blocks.setdefault((stamps[0],key),(who,kind,t))

    def observe(self, now, ball, players, way):
        if not ball or way not in (-1, 1) or not players:
            self.frames.clear()
            return
        self.frames.append((now, ball, players, way))
        if len(self.frames) < 3:
            return
        (start, (x0,y0), _, first), (t, (x,y), defenders, side), _ = self.frames
        if first != way or side != way or not (0 < t-start <= .45 and 0 < now-t <= .45):
            return
        for key in "ab":
            sign = way if key == "a" else -way
            depth = 105-x if sign == 1 else x
            dx = (x-x0)*sign
            back = (x-ball[0])*sign
            # At 25 Hz a 20 m/s shot travels only 0.8 m per picture.
            if not (0 <= depth <= 20 and min(1.5,max(.45,15*(t-start))) <= dx <= 45*(t-start)
                    and dx/(t-start) >= 10 and back >= min(.8,max(.3,8*(now-t)))
                    and hypot(ball[0]-x,ball[1]-y) <= 45*(now-t)):
                continue
            if abs(y+(y-y0)*depth/dx-34) > 3.66:
                continue
            rival = int(key == "a")
            near = [team for team,px,py in defenders if hypot(px-x,py-y) <= 1.6]
            if near != [rival]:
                return
            kind = "blok_garis" if depth <= 1 and abs(y-34) <= 3.66 else "blok"
            self.pending.append((start,t,now,key,kind))
            return


def alerts(p, now, names, columns, grades):
    warnings = []
    labels = dict(METRICS,tembus="Lawan lolos")
    for i,key in enumerate("ab"):
        word, reasons = grades[i]
        recent = p.exposures.verdict(now,60,i).startswith("MUDAH")
        if recent and p.exposures.confidence(now,60,i) in ("sedang","tinggi"):
            counts = Counter(k for t,side,_,k in p.exposures.breaches
                             if side == i and now-60 < t <= now)
            reason = ", ".join(f"{labels.get(k,k)} {n}×" for k,n in counts.most_common(2))
            reason += " (60 dtk)"
        elif word == "RAPUH":
            reason = ", ".join(reasons[-2:]) or "rapuh sepanjang laga"
        else:
            continue
        lane = columns.get("ditembus_dari_"+key)
        warnings.append(f"Pertahanan {names[key]} bermasalah · {reason}" +
                        (f" · sering ditembus dari {lane}" if lane else ""))
    return "\n".join(warnings)


def leaders(rows,names):
    ranked = [r for r in rows if r["sure"] and r["mark"] is not None
              and any(r["did"].get(k) for k in WORTH if WORTH[k])]
    if not ranked:
        return "MOTM · menunggu data pemain"
    best = max(r["mark"] for r in ranked)
    winners = [f"{names[r['team']]} {r['name']}" for r in ranked if r["mark"] == best]
    extra = f" dan {len(winners)-2} lainnya" if len(winners)>2 else ""
    return "MOTM sementara · "+" / ".join(winners[:2])+extra+f" {best:.1f}"


class Ratings:
    def __init__(self):
        self.previous = {}
        self.last = ""
        self.saved = None

    def update(self,rows,names):
        changes = []
        current = {}
        for r in rows:
            if r["mark"] is None:
                continue
            key = r["team"],r["number"],r["name"]
            mark,old = self.previous.get(key,(6,{}))
            current[key] = r["mark"],dict(r["did"])
            if r["mark"] == mark:
                continue
            events = [WORDS.get(k,k) for k in WORTH if r["did"].get(k,0)>old.get(k,0)]
            why = ", ".join(events) or "koreksi kejadian"
            changes.append(f"{names[r['team']]} {r['name']} {mark:.1f} → {r['mark']:.1f} ({why})")
        self.previous = current
        if changes:
            self.last = " · ".join(changes[:2])
            if len(changes)>2:
                self.last += f" · +{len(changes)-2} pemain"
        return self.last

    def save(self,folder,match,rows,names):
        data = [dict(tim=names[r["team"]],nama=r["name"],nomor=r["number"],
                     nilai=r["mark"],aksi=r["did"],cukup=r["sure"])
                for r in rows if r["mark"] is not None]
        if not folder or not data or self.saved == (match,data):
            return
        if not match or not match.replace("_","").isdigit():
            raise OSError("Identitas laga tidak valid")
        path = Path(folder)/"rating_saba"/(match+".json")
        path.parent.mkdir(parents=True,exist_ok=True)
        record = dict(waktu=datetime.now().isoformat(timespec="seconds"),
                      laga=" vs ".join(names.values()),motm=leaders(rows,names),pemain=data)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,
                                  default=lambda value:value.item()),encoding="utf8")
        tmp.replace(path)
        self.saved = match,data


def history(folder):
    if not folder:
        return "Penyimpanan catatan dinonaktifkan."
    lines = []
    prior = {}
    for path in sorted((Path(folder)/"rating_saba").glob("*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf8"))
            group = [f"{item['waktu']}  {item['laga']}  ·  {item['motm']}"]
            for r in item["pemain"]:
                key = r["tim"],r["nama"],r["nomor"]
                delta = r["nilai"]-prior[key] if key in prior else None
                group.append(f"  {key[0]}  {key[2]} {key[1]}   {r['nilai']:.1f}"+
                             (f"  ({delta:+.1f})" if delta is not None else ""))
                prior[key] = r["nilai"]
            lines.append("\n".join(group))
        except (OSError,ValueError,KeyError,TypeError):
            lines.append(f"Gagal membaca {path.name}")
    return "\n\n".join(reversed(lines)) or "Belum ada rating SABA tersimpan."
