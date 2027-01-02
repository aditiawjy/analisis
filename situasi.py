"""Plain-language answer to "what is happening now?", from recent evidence only."""
from collections import namedtuple

from exchange import answering, exchange_text
from possession_tracker import relative

Reading = namedtuple("Reading","level title detail team")
RECENT = 3.
PAUSES = {"Dugaan replay":"Sedang tayangan ulang","Transisi kamera":"Kamera sedang berpindah",
          "Di luar lapangan":"Kamera tidak menyorot lapangan","Gambar diam":"Gambar video berhenti"}


def moving_side(patterns,now):
    """Team that clearly pushed forward while the other dropped back."""
    spent = [0.,0.]
    for t,dt,m in reversed(patterns.samples):
        if now-t>RECENT:
            break
        side = m.attacking_side() if m and dt else None
        if side is not None:
            spent[side] += dt
    i = int(spent[1]>spent[0])
    return i if spent[i]>=1. and spent[i]>=2*spent[1-i] else None


def visible_box(patterns):
    """-1 or 1 when the left or right penalty box is in view."""
    pitch = getattr(patterns.tracker.body,"pitch",None)
    outline = getattr(pitch,"outline",None)
    if outline:
        return outline.side
    return {16.5:-1,88.5:1}.get(getattr(getattr(pitch,"view",None),"field_x",None))


def read(patterns,now,names=None):
    p = patterns
    if p.paused=="Turun minum":
        return Reading("jeda","TURUN MINUM","Statistik tersimpan. Menunggu babak kedua.",None)
    if p.paused:
        return Reading("jeda","JEDA",PAUSES.get(p.paused,p.paused)+". Hitungan berhenti sementara.",None)
    teams = p.tracker.teams
    if not teams:
        return Reading("tunggu","MENGENALI TIM","Mencari warna kaus kedua tim.",None)
    recent = [q for q in p.quality if now-q[0]<=2]
    if recent and sum(q[2] for q in recent)<.2*len(recent):
        return Reading("tunggu","PERMAINAN TIDAK TERLIHAT",
                       "Kamera dekat atau hanya satu tim yang terlihat.",None)
    names = [(names or {}).get(team) or team for team in teams]
    mode = p.tracker.orientation
    if mode.conflict and not mode.manual:
        return Reading("tunggu","ARAH SERANGAN BELUM PASTI",
                       "Klik Atur tim untuk memilih sisi gawang.",None)
    guess = not mode.manual and not mode.confirmed

    def result(level,team,title,detail,sure=True):
        if (guess or not sure) and level=="serang":
            level,title = "mungkin","KEMUNGKINAN "+title
        if guess:
            detail += " Arah masih perkiraan."
        elif level=="serang" and answering(p,now,team):
            detail += f" Langsung membalas serangan {names[1-team]}."
        return Reading(level,title,detail,team)

    def upper(i):
        return names[i].upper()

    # A recent touch or an interpolated pass does not establish the current owner.
    latest = p.possession.history[-1] if p.possession.history else None
    fresh = latest is not None and 0<=now-latest.time<=.55 and latest.seen
    control = fresh and latest.owner>=0
    if fresh and getattr(latest,"reason","")=="Diperebutkan":
        return result("tenang",None,"BOLA DIPEREBUTKAN","Kedua tim dekat dengan bola.")
    if fresh and not control:
        estimate = getattr(latest,"screen_owner",-1)
        if estimate>=0:
            return result("mungkin",estimate,f"PERKIRAAN KONTROL {upper(estimate)}",
                          "Bola mengikuti kaki pemain. Posisi di lapangan belum terpetakan.")
        if getattr(latest,"reason","")=="Bola bebas":
            return result("tenang",None,"BOLA BEBAS","Bola terlihat. Menunggu sentuhan berikutnya.")
    # A seen entry into the box is the strongest sign of an attack.
    if p.entries.events:
        stamp,key = p.entries.events[-1]
        i = int(key=="b")
        if 0<=now-stamp<=4 and fresh:
            kind = p.entries.origin(stamp,key,now)
            expected = 1-i if kind=="sendiri" else i
            if control and latest.owner!=expected:
                kind = None
            if kind=="sendiri" and control:
                return result("bangun",1-i,f"{upper(1-i)} PEGANG BOLA DI BELAKANG",
                              "Bola dimainkan di kotaknya sendiri, bukan serangan.")
            if kind in ("serangan","tak_pasti") and (control or now-stamp<=1):
                return result("serang",i,f"{upper(i)} MENYERANG",
                              f"Bola baru masuk kotak penalti {names[1-i]}.",kind=="serangan")

    sample = latest if control else None
    owner = sample.owner if sample else None
    place = latest.absolute if fresh else None

    def depth(i):
        return relative(place,p.tracker.direction*(-1)**i)

    push = moving_side(p,now)
    if owner is not None:
        rival = names[1-owner]
        if sample and sample.counter:
            return result("serang",owner,f"{upper(owner)} SERANGAN BALIK",
                          f"Bola baru direbut dan langsung dibawa ke arah gawang {rival}.")
        if place is not None:
            if depth(owner)>70:
                return result("serang",owner,f"{upper(owner)} MENYERANG",
                              f"{names[owner]} pegang bola di daerah pertahanan {rival}.")
            if depth(owner)<35:
                return result("bangun",owner,f"{upper(owner)} PEGANG BOLA DI BELAKANG",
                              "Masih di daerah sendiri, belum menyerang.")
            if push==owner:
                return result("serang",owner,f"{upper(owner)} MULAI MENYERANG",
                              f"Bola di tengah, pemainnya maju dan {rival} mundur.")
            return result("bangun",owner,f"{upper(owner)} PEGANG BOLA DI TENGAH",
                          "Sedang menyusun serangan.")
        if push==owner:
            return result("serang",owner,f"{upper(owner)} MENYERANG",
                          f"{names[owner]} pegang bola dan maju, {rival} mundur.",False)
        return result("bangun",owner,f"{upper(owner)} PEGANG BOLA",
                      "Letak bola di lapangan belum terbaca.")
    attack = p.attacks.active
    if attack and place is not None and attack.kind(p.tracker.direction)=="serangan":
        i = 0 if attack.side==p.tracker.direction else 1
        if depth(i)>70:
            return result("serang",i,f"{upper(i)} MENYERANG",f"Bola di daerah pertahanan {names[1-i]}.",
                          attack.votes(i)[0]>=2)
    if push is not None:
        box = visible_box(p)
        own = box is not None and box!=p.tracker.direction*(-1)**push
        if (depth(push)<35 if place is not None else own):
            return result("bangun",push,f"{upper(push)} KELUAR DARI DAERAH SENDIRI",
                          "Pemainnya mulai maju, belum sampai menyerang.")
        where = "Kontrol belum pasti." if fresh else "Bola tidak terlihat jelas."
        if place is not None:
            where = "Bola di daerah "+(names[1-push] if depth(push)>70 else
                                       "tengah")+"."
        return result("serang",push,f"{upper(push)} MENYERANG",
                      f"Pemainnya maju, {names[1-push]} mundur. {where}",False)
    likely = getattr(latest,"likely",-1) if latest is not None and 0<=now-latest.time<=.55 else -1
    if likely>=0:
        where = "" if place is None else (f" Bola di daerah {names[1-likely]}." if depth(likely)>70 else
                                          " Bola di daerah sendiri." if depth(likely)<35 else " Bola di tengah.")
        return result("mungkin",likely,f"PERKIRAAN {upper(likely)} PEGANG BOLA",
                      ("Baru satu sentuhan terlihat." if fresh else
                       f"Bola tertutup sebentar, terakhir di kaki {names[likely]}.")+where)
    if place is not None:
        first = depth(0)
        where = (f"DAERAH {upper(1)}" if first>70 else f"DAERAH {upper(0)}" if first<35 else "TENGAH")
        return result("tenang",None,f"BOLA DI {where}","Belum jelas siapa yang pegang bola.")
    if fresh:
        return result("tenang",None,"BOLA TERLIHAT","Penguasaan belum terkonfirmasi.")
    return result("tenang",None,"BELUM ADA SERANGAN JELAS","Kedua tim belum terlihat maju, bola tidak terlihat.")


class Situation:
    """Keep the headline readable: ignore changes that last under half a second."""
    def __init__(self):
        self.shown = self.candidate = None
        self.since = self.stamp = 0.

    def update(self,reading,now,*,immediate=False):
        lost = self.shown and (self.shown.team!=reading.team or reading.level in ("tenang","mungkin","tunggu")) and (
            "PEGANG BOLA" in self.shown.title or "pegang bola" in self.shown.detail)
        if (immediate or self.shown is None or lost or reading.title in ("BOLA DIPEREBUTKAN","BOLA BEBAS")
                or reading.title==self.shown.title or reading.level=="jeda" or self.shown.level=="jeda"):
            if self.shown is None or reading.title!=self.shown.title:
                self.stamp = now
            self.shown,self.candidate = reading,None
            return reading
        if self.candidate!=reading.title:
            self.candidate,self.since = reading.title,now
        # An attack stays on screen a little longer than the evidence for it.
        hold = 1.5 if self.shown.level in ("serang","mungkin") and reading.level=="tenang" else .5
        # A brief doubt about the direction is not worth interrupting for.
        if reading.level=="tunggu" and self.shown.level!="tunggu":
            hold = 3. if reading.title.startswith("ARAH") else 1.
        if now-self.since>=hold:
            self.shown,self.candidate,self.stamp = reading,None,now
        return self.shown


def openness_text(reading,elapsed=0,names=None):
    """One sentence about the last minute; `names` turns shirt colours into the names on the scoreboard."""
    state = reading["keterbukaan"]
    if state=="Mengisi":
        return f"1 MENIT TERAKHIR:  mengumpulkan data, {min(60,int(elapsed))} dari 60 detik"
    swing = "" if state=="Jeda" else exchange_text(reading)
    played = reading.get("detik_dinilai","")
    note = f"  (dari {played} detik permainan)" if played!="" and played<50 else ""
    if reading["keyakinan_keterbukaan"]=="Rendah":
        note += "  (belum yakin)"
    if swing:
        score = reading["skor_keterbukaan"]
        return "1 MENIT TERAKHIR:  "+swing+(f"  ·  {state.lower()} {score}/100{note}" if score!="" else f"  ·  terbuka{note}" if state=="Terbuka" else "")
    if reading["skor_keterbukaan"]=="" and state=="Terbuka":      # seen from the threats alone
        return f"1 MENIT TERAKHIR:  TERBUKA  ·  kedua tim mengancam kotak lawan{note}"
    if reading["skor_keterbukaan"]=="":
        return "1 MENIT TERAKHIR:  "+("jeda" if state=="Jeda" else "belum cukup terbaca")
    way = reading["arah_gerak"]
    if way.startswith("Satu arah"):
        team = way.split(" · ")[-1]
        text = ((names or {}).get(team) or team)+" lebih banyak menyerang"
    else:
        text = {"Dua arah":"kedua tim bergantian menyerang","Minim gerak maju":"jarang ada serangan"}.get(
            way,"belum ada pola tetap")
    if way=="Dua arah" and reading.get("saling_serang")=="TIDAK" and not reading["ganti_serangan"]:
        text = "kedua tim bergantian maju, belum saling serang"
    trend = {"Naik":", makin terbuka","Turun":", makin tertutup"}.get(reading["tren_keterbukaan"],"")
    return f"1 MENIT TERAKHIR:  {state.upper()} ({reading['skor_keterbukaan']}/100)  ·  {text}{trend}{note}"


def plain(text):
    """Reports are also written to CSV, so only the wording on screen changes."""
    for old,new in (("Kontrol belum pasti","Belum pasti siapa pegang bola"),("Kontrol","Penguasaan bola"),("minim gerakan menyerang","jarang menyerang"),
                    ("Sebagian besar interval terhenti atau berganti kamera","Banyak jeda atau tayangan ulang")):
        text = text.replace(old,new)
    return text
