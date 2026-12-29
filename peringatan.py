"""Tell the user why the reading is poor, and what they can do about it."""

FROZEN = "Gambar diam"
AWAY = "Di luar lapangan"
HIDDEN = "Video tidak terlihat"
SLOW = 5.           # pictures a second; short passes and headers are lost below about 7


def diagnose(patterns,now,covered=False,width=None):
    """The most useful advice for the last half minute, or an empty string."""
    rows = [q for q in patterns.quality if 0<=now-q[0]<=30]
    if not rows or now-rows[0][0]<8:
        return ""

    def lasting(reasons,seconds):
        """True when every sample of the last seconds has one of these reasons."""
        part = [q for q in rows if now-q[0]<=seconds]
        return bool(now-rows[0][0]>=seconds-1 and part and all(q[4] in reasons for q in part))

    if lasting((FROZEN,),8):
        if covered:
            return "Gambar video membeku karena jendelanya tertutup. Tampilkan jendelanya, atau buka SABA lewat buka_saba.py."
        return "Gambar video membeku. Putar lagi videonya atau muat ulang halaman SABA."
    if lasting((HIDDEN,),8):
        return "Video tidak bisa dibaca. Tampilkan jendela SABA di layar."
    if lasting((AWAY,FROZEN,HIDDEN),25):
        return "Lapangan tidak terlihat. Buka tab pertandingan, atau pilih ulang area video."
    active = [q for q in rows if not q[4]]
    # Close-ups between replays, such as after a goal, are normal.
    if len(active)<30 or len(active)<.95*len(rows) or now-rows[0][0]<25:
        return ""
    seen = sum(q[1] for q in active)/len(active)
    both = sum(q[2] for q in active)/len(active)
    if seen<.35:
        if width and width<1000:
            return "Pemain jarang terbaca. Perbesar video SABA, lalu pilih ulang areanya."
        return "Pemain jarang terbaca. Pastikan area video pas dan tidak tertutup."
    tracker = patterns.tracker
    if tracker.teams and both<.3:
        return f"Salah satu tim jarang terbaca. Kalau warnanya bukan {' dan '.join(tracker.teams)}, klik Atur tim."
    mode = tracker.orientation
    if tracker.teams and mode.conflict and not mode.manual:
        return "Arah serangan meragukan. Klik Atur tim, lalu pilih sisi gawang."
    if len(rows)<SLOW*(now-rows[0][0]):
        return "Pembacaan lambat, operan dan sundulan bisa terlewat. Tutup program atau tab lain yang berat."
    return ""


class Warning:
    """Show advice only when it persists, and keep it long enough to read."""
    AGAIN = 120.        # seconds until the terminal hears the same advice once more

    def __init__(self):
        self.text = self.candidate = ""
        self.since = self.shown = float("-inf")
        self.told = {}

    def update(self,text,now):
        if text==self.text:
            self.candidate = text
            return self.text
        if text!=self.candidate:
            self.candidate,self.since = text,now
        if now-self.since>=2 and (not self.text or now-self.shown>=5):
            self.text,self.shown = text,now
            # A bad stream freezes and vanishes in turn; the window shows it anyway.
            if text and now-self.told.get(text,float("-inf"))>=self.AGAIN:
                self.told[text] = now
                print(f"Peringatan: {text}",flush=True)
        return self.text
