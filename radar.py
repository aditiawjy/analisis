from collections import deque

import numpy as np


class Pressure:
    columns = ("radar_valid_detik", "tekanan_detik", "masuk_kotak_kiri", "masuk_kotak_kanan",
               "kembali_tengah", "tanpa_masuk_kotak", "penanda_sekitar_bola", "momentum", "hasil_visual")

    def __init__(self):
        self.history = deque()
        self.previous = None
        self.visited_box = False
        self.started = False
        self.goals = deque()

    def observe(self, now, radar, gap=False):
        if not radar or not radar[2]:
            self.previous = None
            return
        light, dark, (x, y), zone = radar
        side = zone.split()[-1]
        box = zone.startswith("kotak")
        near = sum((px-x)**2 + ((py-y)*.65)**2 <= 100 for px, py in light + dark)
        if self.previous and not gap and now - self.previous[0] <= 1:
            start, old, was_box = self.previous
            entry = side if box and not was_box and old in ("tengah", side) else ""
            back = old != "tengah" and side == "tengah"
            failed = back and self.started and not self.visited_box
            if old != side:
                self.started = old == "tengah"
                self.visited_box = False
            self.history.append((start, now, old != "tengah", entry, back, failed, near))
        else:
            self.started = self.visited_box = False
        self.visited_box |= box
        self.previous = now, side, box
        while self.history and self.history[0][1] <= now - 60:
            self.history.popleft()

    def summary(self, now, score_known):
        while self.goals and self.goals[0] <= now - 60:
            self.goals.popleft()
        valid, pressure = [0., 0.], [0., 0.]
        left = right = back = failed = 0
        density = 0.
        for start, end, active, entry, returned, missed, near in self.history:
            if end <= now - 60:
                continue
            for i, stop in enumerate((now - 30, now)):
                dt = max(0., min(stop, end) - max(start, stop - 30))
                valid[i] += dt
                pressure[i] += dt * active
                density += dt * near
            left += entry == "kiri"
            right += entry == "kanan"
            back += returned
            failed += missed
        total = sum(valid)
        if not self.previous or now - self.previous[0] > 1 or total < 10:
            return (round(total, 1), "", "", "", "", "", "", "-", "Data radar kurang")
        trend = "Menunggu"
        if min(valid) >= 15:
            change = pressure[1]/valid[1] - pressure[0]/valid[0]
            trend = "Naik" if change > .15 else "Turun" if change < -.15 else "Stabil"
        result = "Campuran"
        if self.goals:
            result = "Gol terdeteksi"
        elif left + right >= 2:
            result = "Tekanan berulang" + (", belum ada gol terdeteksi" if score_known else "")
        elif failed >= 2 and not left + right:
            result = "Sering kembali tanpa masuk kotak"
        elif sum(pressure) < .2 * total:
            result = "Dominan di tengah"
        return (round(total, 1), round(sum(pressure), 1), left, right, back, failed,
                round(density/total, 1), trend, result)


def markers(mask):
    points = set(zip(*np.nonzero(mask)))
    result = []
    while points:
        group = [points.pop()]
        for y, x in group:
            for i in range(y - 1, y + 2):
                for j in range(x - 1, x + 2):
                    if (i, j) in points:
                        points.remove((i, j))
                        group.append((i, j))
        if 3 <= len(group) <= 70:
            y, x = np.mean(group, axis=0)
            result.append((round(float(x / 1.79), 1), round(float(y / 1.05), 1)))
    return sorted(result)


def detect_radar(rgb):
    """AI Rivals: coordinates in percent from top left, not team identities."""
    h, w = rgb.shape[:2]
    if w < 800 or h < 450:
        return None
    ys = (np.linspace(.802, .947, 106) * h).astype(int)
    xs = (np.linspace(.43, .57, 180) * w).astype(int)
    r, g, b = rgb[ys[:, None], xs, :3].astype(np.int16).transpose(2, 0, 1)
    bg = np.median(g)
    # Require the dark panel, brighter turf outside and a halfway line.
    sides = rgb[ys[:, None], (int(.42*w), int(.58*w)), 1]
    if not 35 < bg < 135 or np.median(sides) < bg + 15:
        return None
    if np.median(g[:, 86:94].max(axis=1)) < bg + 12:
        return None
    orange = (r > 145) & (r > g + 15) & (g > b + 35)
    white = (r > 150) & (g > 150) & (b > 140)
    light = (r > 115) & (g > 130) & (r > b + 35) & ~orange
    dark = (g < bg - 19) & (r < 49)
    if 3 <= len(markers(white)) <= 11:
        light = white
        orange = (r > 150) & (g > b + 55) & (r > g - 15)
        # Exclude dark outlines around white dots and the ball.
        around = np.lib.stride_tricks.sliding_window_view(np.pad(white | orange, 3), (7, 7))
        dark &= ~around.any(axis=(-2, -1))
    if max(mask.mean() for mask in (orange, light, dark)) > .12:
        return None
    a, b_team, balls = map(markers, (light, dark, orange))
    if not (3 <= len(a) <= 11 and 3 <= len(b_team) <= 11):
        return None
    ball = balls[0] if len(balls) == 1 else None
    zone = ""
    if ball:
        x, y = ball
        side = "kiri" if x < 50 else "kanan"
        zone = "tengah" if 100 / 3 <= x <= 200 / 3 else side
        if min(x, 100 - x) <= 17 and 20 <= y <= 80:
            zone = "kotak penalti " + side
    return a, b_team, ball, zone


def _blobs(mask):
    """Connected horizontal runs, 8-neighbour connectivity."""
    active = []
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
        current = []
        for x, stop in edges.reshape(-1, 2):
            hits = list({id(p): p for a, b, p in active if a <= stop and b >= x}.values())
            group = hits[0] if hits else []
            for other in hits[1:]:
                if other is group:
                    continue
                group.extend(other)
                for run in active + current:
                    if run[2] is other:
                        run[2] = group
            group.append((x, stop, y))
            current.append([x, stop, group])
        remaining = {id(p) for _, _, p in current}
        for key, group in {id(p): p for _, _, p in active}.items():
            if key not in remaining:
                yield group
        active = current


def goal_posts(white, grass):
    """Find a sloping crossbar with posts below both ends in the wide TV view."""
    # Mirror the left end so the near post is always to the right.
    found = []
    for reverse in (False, True):
        mask = (white[:, ::-1] if reverse else white)[:, 425:]
        turf = (grass[:, ::-1] if reverse else grass)[:, 425:]
        wide = mask.copy()
        wide[:, 1:] |= mask[:, :-1]
        wide[:, :-1] |= mask[:, 1:]
        sums = np.pad(wide.cumsum(axis=0), ((1, 0), (0, 0)))
        support = sums[28:] - sums[:-28]
        # The upper end of each run should have clear space above.
        starts = (support[6:270] >= 19) & ((sums[6:270]-sums[:264]) <= 4)
        starts[:39] = False
        ys, xs = np.nonzero(starts)
        if not 2 <= len(xs) <= 1200:
            continue
        i, j = np.where((xs[None,:]-xs[:,None] >= 19) &
                        (xs[None,:]-xs[:,None] <= 61) &
                        (ys[None,:]-ys[:,None] >= 12) &
                        (ys[None,:]-ys[:,None] <= 57))
        if not len(i):
            continue
        plausible = (ys[j]-ys[i] <= (xs[j]-xs[i])*1.5) & (ys[j]-ys[i] >= (xs[j]-xs[i])*.45)
        i, j = i[plausible], j[plausible]
        if not len(i) or len(i) > 20000:
            continue
        fraction = np.linspace(.1, .9, 17)
        xx = np.rint(xs[i,None]+(xs[j]-xs[i])[:,None]*fraction).astype(int)
        yy = np.rint(ys[i,None]+(ys[j]-ys[i])[:,None]*fraction).astype(int)+6
        best = np.zeros(len(i))
        for offset in range(-4, 11):
            votes = wide[yy+offset, xx].mean(axis=1)
            best = np.maximum(best, votes)
        for k in np.argsort(-best)[:200]:
            if best[k] < .64:
                break
            x, y = int(xs[i[k]]), int(ys[i[k]])+6
            u, v = int(xs[j[k]]), int(ys[j[k]])+6
            if x < 12 or u+10 >= mask.shape[1]:
                continue
            if turf[y+8:y+32,x-12:x-2].mean() < .52:
                continue
            # Behind a goal there is netting, advertising or stands, not open turf.
            if turf[v-12:v+12, u+5:u+30].mean() > .93:
                continue
            if mask[v+5:v+27,u+2:u+10].mean() > .3:
                continue
            cx = 425+(x+u)//2
            found.append((639-cx if reverse else cx, (y+v)//2+21))
            break
    return found[0] if len(found) == 1 else None


def detect_pitch(rgb, tracker=None, now=None, player_points=None, football=None):
    """Screen coordinates only. Reject ambiguous balls and non-turf backgrounds."""
    h, w = rgb.shape[:2]
    if w < 480 or h < 270:
        return [], None, None
    ys = np.arange(360) * h // 360
    xs = np.arange(640) * w // 640
    r, g, b = rgb[ys[:, None], xs, :3].astype(np.int16).transpose(2, 0, 1)
    grass = (g > r + 9) & (g > b + 12) & (g > 40)
    if grass.mean() < .38:
        return [], None, None
    white = (r > 150) & (g > 150) & (b > 135) & (abs(r-b) < 55)
    mask = white | (r > g + 25) | (b > g + 12) | ((g < 70) & ~grass)
    mask[:47] = mask[319:] = False
    mask[:, :10] = mask[:, -10:] = False
    players, balls, nets = [], [], []
    for blob in _blobs(white):
        x, right = min(t[0] for t in blob), max(t[1] for t in blob)
        y, bottom = min(t[2] for t in blob), max(t[2] for t in blob) + 1
        width, height = right-x, bottom-y
        # A bright net near a flank, with turf on the field-facing side.
        if (23 <= width <= 92 and 43 <= height <= 125 and (right < 205 or x > 435)
                and y > 52 and bottom < 310 and white[y:bottom, x:right].mean() > .06
                and white[y:bottom, x:right].sum(axis=0).max() >= height*.45):
            edge = right if right < 205 else x
            turf = grass[y:bottom, edge:edge+25] if right < 205 else grass[y:bottom, edge-25:edge]
            if turf.mean() > .52:
                nets.append((int(edge), int((y+bottom)//2)))
    if player_points is not None:
        players = player_points
    else:
        for blob in _blobs(mask):
            x, right = min(t[0] for t in blob), max(t[1] for t in blob)
            y, bottom = min(t[2] for t in blob), max(t[2] for t in blob) + 1
            width, height = right-x, bottom-y
            if width > 22 or height > 42:
                continue
            area = sum(j-i for i, j, _ in blob)
            if area < 4 or grass[y-6:bottom+6, x-6:right+6].mean() < .45:
                continue
            center = (int((x+right)//2), int((y+bottom)//2))
            if 10 <= height and 4 <= width <= height and area >= 28:
                players.append(center)
    # Separate white cores from nearby dark boots and shadows.
    cores = white & (g >= 178) & (r >= 157)
    cores[:26] = cores[319:] = False
    cores[:47, :128] = cores[:47, 570:] = False
    close_candidates = []
    for blob in _blobs(cores):
        x, right = min(t[0] for t in blob), max(t[1] for t in blob)
        y, bottom = min(t[2] for t in blob), max(t[2] for t in blob) + 1
        width, height = right-x, bottom-y
        if not (6 <= x <= 628 and 2 <= width <= 6 and 2 <= height <= 6
                and abs(width-height) <= 2 and cores[y:bottom, x:right].mean() >= .55):
            continue
        turf = grass[y-5:bottom+5, x-5:right+5].mean()
        if g[y:bottom, x:right].max() < 192:
            continue
        center = (int((x+right)//2), int((y+bottom)//2))
        if (tracker is not None and turf >= .60 and width >= 3 and height >= 3
                and abs(width-height) <= 1 and cores[y:bottom,x:right].mean() >= .67
                and any(4 <= abs(px-center[0]) <= 15 and 3 <= center[1]-py <= 16
                        for px, py in players)):
            close_candidates.append(center)
        if turf < .87:
            continue
        ring = mask[y-6:bottom+6, x-6:right+6]
        if ring.sum() - mask[y:bottom, x:right].sum() > 3:
            continue
        # Reject isolated boots beneath a jersey and markings on long white lines.
        above = mask[max(0, y-19):y-5, x-5:right+5]
        if above.mean() > .22:
            continue
        strip = r[y-10:bottom+10, x-4:right+4]
        if (strip.max(axis=1) > 140).sum() >= height + 10:
            continue
        balls.append((int((x+right)//2), int((y+bottom)//2)))
    ball = balls[0] if len(balls) == 1 and 4 <= len(players) <= 26 else None
    if tracker is not None:
        reliable = 4 <= len(players) <= 26
        if football is not None and reliable:
            balls = fuse_ball_candidates(football, balls, tracker, now)
        ball = tracker.observe(now, balls if reliable else [], close_candidates if reliable else [])
    posts = goal_posts((r > 145) & (g > 155) & (b > 118) & (abs(r-b) < 78), grass)
    return players, ball, posts or (nets[0] if len(nets) == 1 else None)

    
def fuse_ball_candidates(detections, visual, tracker=None, now=None):
    """Prefer agreement. A weak isolated detection can only continue a recent track."""
    supported = []
    for score, (x, y) in detections:
        if any(np.hypot(x-u, y-v) <= 6 for u, v in visual):
            supported.append((x, y))
    if supported:
        return supported
    strong = [p for score, p in detections if score >= .30]
    if strong:
        return strong
    if tracker is not None and tracker.points:
        last, (x, y) = tracker.points[-1]
        if 0 < now-last <= .45:
            near = [p for score, p in detections if score >= .15
                    and np.hypot(x-p[0], y-p[1]) <= 12 + 65*(now-last)]
            if near:
                return near
    return visual


class BallTracker:
    """Associate visible detections only. Coordinates are relative to the screen."""

    def __init__(self):
        self.points = deque(maxlen=3)
        self.direction = None

    def observe(self, now, balls, close_candidates=()):
        self.near_foot = False
        self.direction = None
        if self.points and not 0 < now - self.points[-1][0] <= .8:
            self.points.clear()
        if not balls and not close_candidates:
            return None
        if not self.points:
            if len(balls) == 1:
                self.last_clear = now
                self.points.append((now, balls[0]))
            return None
        last, (x, y) = self.points[-1]
        dt = now - last
        px, py = x, y
        if len(self.points) >= 2:
            start, (x0, y0) = self.points[-2]
            factor = min(1, dt / (last - start))
            px += factor * (x - x0)
            py += factor * (y - y0)
        # A boot-adjacent spot cannot start a track or extend it indefinitely.
        if (not balls and len(self.points) >= 2 and dt <= .42
                and now - getattr(self, "last_clear", -10) <= .65):
            nearby = [point for point in close_candidates
                     if np.hypot(point[0]-px, point[1]-py) <= 18]
            if nearby:
                balls = nearby
                self.near_foot = True
        ranked = sorted((np.hypot(a-px, b-py), (a,b)) for a,b in balls
                        if np.hypot(a-x, b-y) <= 14 + 245*dt)
        if not ranked or (len(ranked) > 1 and ranked[1][0]-ranked[0][0] < 10):
            return None
        point = ranked[0][1]
        if not self.near_foot:
            self.last_clear = now
        self.points.append((now, point))
        dx = point[0] - self.points[0][1][0]
        self.direction = "kanan" if dx > 8 else "kiri" if dx < -8 else "stabil"
        return point


# Calibrated from verified broadcasts. Value: home kit, away kit, home attacks
# right in the first half. Do not infer home from the left-hand player HUD.
KIT_PROFILES = {
    "POL vs MEX": ("putih", "hijau", True),
    "GRE vs COL": ("putih", "kuning", True),
    "NOR vs ENG": ("merah", "putih", True),
    "NZL vs QAT": ("putih", "merah", True),
    "CZE vs NZL": ("merah", "putih", True),
}


JERSEYS = ("putih", "merah", "biru", "kuning", "hijau", "hitam")


def jersey_groups(rgb, players):
    """Sample the upper body at each candidate, excluding turf, boots and lines."""
    groups = {name: [] for name in JERSEYS}
    h, w = rgb.shape[:2]
    for x, y in players:
        crop = rgb[max(0, (y-7)*h//360):(y+3)*h//360,
                   max(0, (x-4)*w//640):(x+5)*w//640, :3]
        if not crop.size:
            continue
        r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
        masks = [(r > 148) & (g > 148) & (b > 130) & (abs(r-b) < 60),
                 (r > 35) & (r > g+20) & (r > b+9),
                 (b > 62) & (b > g+15) & (b > r+20),
                 (r > 150) & (g > 130) & (r > b+58) & (g > b+40) & (abs(r-g) < 48),
                 (g > 80) & (g > r+24) & (b > r+12) & (b > g-52) & (b <= g+15)]
        masks[1] &= ~masks[3]
        # Exclude saturated dark reds/blues and shaded grass.
        masks.append((crop.max(axis=2) < 78) & (np.ptp(crop, axis=2) <= 22) & (g <= r+12))
        if masks[0].mean() > .15 and (g < 25).mean() > .25:
            continue
        scores = sorted((mask.mean(), name) for name, mask in zip(groups, masks))
        if scores[-1][0] >= .17 and scores[-1][0] - scores[-2][0] > .08:
            groups[scores[-1][1]].append((x, y))
    return groups


class TeamEvents:
    """Conservative visual candidates, never official shots or shots on target."""
    def __init__(self, teams=None, kit=None):
        self.kit = kit
        self.colors = deque(maxlen=20)
        self.sot_candidates = {"home": 0, "away": 0}
        self.counts = {"home": [0, 0], "away": [0, 0]}
        self.samples = {"home": 0, "away": 0, "unknown": 0}
        self.duration = dict.fromkeys(self.samples, 0.0)
        self.observed = set()
        self.cooldown = {}
        self.profile = teams
        self.half = None
        self.reset_track()

    def reset_track(self):
        self.sample_time = None
        self.net_seen = None
        self.used_net = None
        self.last = None
        self.owner = None
        self.visible = {}
        self.side = None

    def suggestion(self):
        if len(self.colors) < 5:
            return ""
        ranked = sorted(self.colors[0], key=lambda c: sum(f[c] for f in self.colors), reverse=True)
        if len(ranked) < 2 or any(sum(f[c] >= 2 for f in self.colors) < len(self.colors)/2 for c in ranked[:2]):
            return ""
        return " / ".join(ranked[:2])

    def confirm(self, kit):
        if self.kit != kit:
            self.reset_track()
            self.kit = kit

    def observe(self, now, groups, ball, net, teams, half, foot_hint=None, stable_view=True):
        self.used_net = None
        if not stable_view:
            self.net_seen = None
        # Only credit a continuous interval when both ends agree.
        start, prior = self.sample_time, self.side
        self._observe(now, groups, ball, net, teams, half, foot_hint)
        if not self.visible:
            return
        if self.sample_time is not None and start is not None and 0 < now-start <= 1:
            key = prior if prior and prior == self.side else "unknown"
            self.duration[key] += now-start
        self.sample_time = now

    def _observe(self, now, groups, ball, net, teams, half, foot_hint):
        self.visible = {}
        self.side = None
        if self.profile != teams:
            self.__init__(teams)
        if self.half != half:
            self.last = self.owner = None
            self.net_seen = None
            self.half = half
        self.colors.append({color: len(points) for color, points in groups.items()})
        profile = self.kit or KIT_PROFILES.get(teams)
        if not profile:
            self.reset_track()
            return
        sides = ("home", "away")
        self.visible = {side: groups[color] for side, color in zip(sides, profile[:2])}
        self.samples["unknown"] += 1
        if not ball:
            self.last = None
            if self.owner and now-self.owner[0] > .65:
                self.owner = None
            # A single high-confidence detection near feet can inform possession
            # but never start a shot trajectory or extend the ball track.
            if foot_hint is not None:
                distances = {side: min((np.hypot(x-foot_hint[0], y+9-foot_hint[1])
                                        for x,y in points), default=float("inf"))
                             for side, points in self.visible.items()}
                first, other = sorted(sides, key=distances.get)
                if distances[first] <= 14 and distances[other] > distances[first]+6:
                    self.side = first
                    self.samples[first] += 1
                    self.samples["unknown"] -= 1
                    if self.owner and self.owner[1] != first:
                        self.owner = None
            return
        near = sorted((np.hypot(x-ball[0], y+9-ball[1]), side)
                      for side in sides for x, y in self.visible[side])
        if near and near[0][0] <= 21:
            rivals = [d for d, team in near if team != near[0][1]]
            self.owner = (now, near[0][1]) if not rivals or rivals[0] > near[0][0]+5 else None
        if self.owner and 0 <= now-self.owner[0] <= .65:
            self.side = self.owner[1]
            self.samples[self.side] += 1
            self.samples["unknown"] -= 1
        else:
            self.owner = None
        # Bridge one missed goal detection, never extend the original timestamp.
        if (not net and self.last and self.net_seen == self.last[0]
                and 0 < now - self.last[0] <= .45 and self.last[5]):
            net = self.last[2]
        elif net:
            self.net_seen = now
        if half not in (1, 2) or not net:
            self.last = None
            return
        self.used_net = net
        right = net[0] > 320
        target = "home" if right == (profile[2] == (half == 1)) else "away"
        distance = float(np.hypot(ball[0]-net[0], ball[1]-net[1]))
        previous = self.last
        self.last = now, distance, net, target, ball, self.side
        if not self.owner or now-self.owner[0] > .65 or self.owner[1] != target:
            return
        self.side = target
        if not previous:
            return
        start, old, goal, team, prior_ball, prior_side = previous
        dt = now-start
        if team != target or not 0 < dt <= .55 or np.hypot(net[0]-goal[0], net[1]-goal[1]) > 55:
            return
        # Distances relative to the same goal compensate for camera translation.
        self.observed.add(target)
        gain = old-distance
        # Use motion relative to the posts. Reject sideways passes and dribbles.
        sign = 1 if right else -1
        remaining = sign * (net[0] - ball[0])
        forward = sign * (goal[0] - prior_ball[0]) - remaining
        lateral = (ball[1] - net[1]) - (prior_ball[1] - goal[1])
        attack = distance <= 170 and gain >= 10 and forward >= 7 and remaining >= -5
        projected = ball[1] - net[1] + lateral * remaining / max(forward, 1)
        released = not near or near[0][0] > 16
        shot = (attack and prior_side == target and released and distance <= 95
                and gain >= 24 and forward/dt >= 110 and abs(projected) <= 42)
        for i, hit in enumerate((attack, shot)):
            if hit and now-self.cooldown.get((target, i), -100) >= (5 if i == 0 else 2):
                # Narrow projected corridor only. The broadcast cannot establish height or a save.
                if i == 1 and abs(projected) <= 18 and abs(lateral) <= .6*forward:
                    self.sot_candidates[target] += 1
                self.counts[target][i] += 1
                self.cooldown[target, i] = now

    def summary(self, teams):
        profile = self.kit or KIT_PROFILES.get(teams)
        if not profile or not self.visible:
            return "Tim belum terpetakan"
        labels = []
        for side, color in zip(("home", "away"), profile[:2]):
            attacks, shots = self.counts[side]
            stats = (f"{attacks} kandidat serangan, {shots} kandidat tembakan"
                     if side in self.observed else "serangan/tembakan belum terukur")
            labels.append(f"{side} {color}: {len(self.visible[side])} pemain, {stats}")
        possession = self.side or "belum pasti"
        samples = "/".join(str(self.samples[k]) for k in ("home", "away", "unknown"))
        total = sum(self.samples.values())
        known = total - self.samples["unknown"]
        coverage = f"{100*known/total:.1f}%" if total else "-"
        return (f"Perkiraan penguasaan: {possession} | Cakupan: {coverage} | Sampel home/away/tidak pasti: {samples} | "
                + " | ".join(labels))


class GoalApproach:
    """Independent motion cue. Never assign possession or infer a shot on target."""
    def __init__(self):
        self.anchor = None
        self.last_event = -100
        self.total = 0
        self.last_counted = -100
        self.measured = False

    def count(self, now, team_shot, approach):
        # Both detectors can fire on adjacent frames of the same flight.
        if team_shot or approach is not None:
            self.measured = True
            if now - self.last_counted >= 2:
                self.total += 1
                self.last_counted = now

    def observe(self, now, detections, net):
        if net is None:
            self.anchor = None
            return None
        if detections:
            self.measured = True
        sign = 1 if net[0] > 320 else -1
        if self.anchor:
            start, point, goal = self.anchor
            dt = now - start
            if not 0 < dt <= .55 or np.hypot(net[0]-goal[0], net[1]-goal[1]) > 55:
                self.anchor = None
            elif dt >= .14 and now-self.last_event >= 2:
                for score, ball in detections:
                    remaining = sign*(net[0]-ball[0])
                    advance = sign*(goal[0]-point[0])-remaining
                    cross = ball[1]-net[1] - (point[1]-goal[1])
                    if (score >= .15 and 0 <= remaining <= 85 and advance >= 32
                            and 115 <= advance/dt <= 470 and abs(cross) <= .65*advance
                            and sign*(ball[0]-point[0]) >= 18
                            and abs(ball[1]-net[1]+cross*remaining/advance) <= 38):
                        self.anchor = None
                        self.last_event = now
                        return ball
        if self.anchor is None:
            for score, ball in detections:
                if score >= .45 and 55 <= sign*(net[0]-ball[0]) <= 200 and abs(ball[1]-net[1]) <= 70:
                    self.anchor = now, ball, net
                    break
        return None
