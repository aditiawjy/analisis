"""The chance that the match on screen gets another goal, from how often goals fell in the logs.

79 goals in 3030 watched match minutes, spread evenly after the first quarter of an hour. Shots,
openness, tempo and the goals so far were tested on the next 15 minutes and guessed no better than
this one rate, so they are left out. cek_peluang.py compares it with what happened.
"""
from math import exp
from statistics import mean

RATE = 79/3030      # goals a match minute, both teams together
END = 90.
SOON = 15.
FADE = 15.          # match minutes without a shot of the side in front
SLOW,MIDDLE = 52.,52.     # tempo of the slowest third of the reports; percent of the time the ball is in midfield, busiest third


def minute_of(clock):
    """Match minute of a clock such as 73:42 or ~73:42, or None."""
    try:
        minutes,seconds = clock.lstrip("~").split(":")
        return int(minutes)+int(seconds)/60
    except (AttributeError,ValueError):
        return None


def another_goal(minute,length=END):
    """Percent chance of at least one more goal before the end, or within that many minutes."""
    if minute is None or not 0<=minute<END:
        return None
    return round(100*(1-exp(-RATE*min(length,END-minute))))


def number(value):
    try:
        return float(value)
    except (TypeError,ValueError):
        return None


def stalled(rows):
    """Why the last minute was going nowhere, "" when it was not, None when too little was seen.

    rows are the last four reports of 15 seconds, the newest first. In the old logs slow play was
    followed by somewhat fewer goals and midfield play was not, so the prediction leaves it out.
    """
    rows = list(rows)[:4]
    if len(rows)<4 or any(r.get("laga")!=rows[0].get("laga") for r in rows) or sum(r.get("pola")=="JEDA" for r in rows)>1:
        return None
    box,shots = number(rows[0].get("bola_masuk_total_60s")),[number(rows[0].get(f"tembakan_{k}_60s")) for k in "ab"]
    # A ball that is hardly seen does not enter the box either.
    if box is None or None in shots or sum(r.get("pola")!="JEDA" and r.get("keyakinan") not in ("RENDAH","",None) for r in rows)<2:
        return None
    if box or any(shots):
        return ""
    known = lambda key:[v for r in rows if (v := number(r.get(key))) is not None]
    tempo,middle = known("indeks_tempo"),known("tengah_pct")
    return " dan ".join([text for text,true in (("temponya lambat",len(tempo)>=2 and mean(tempo)<SLOW),
                                               ("bola lama di tengah",len(middle)>=2 and mean(middle)>=MIDDLE)) if true])


def stalled_text(rows):
    why = stalled(rows)
    return f"PERMAINAN MANDEK:  {why}, 1 menit tanpa bola masuk kotak atau tembakan" if why else ""


def fading(rows):
    """The side in front that stopped attacking while the other one threatens: text, "" for no, None when it cannot be told.

    rows are the reports of the match, the newest first. PSG - RSO went from 3-0 to 3-2 after PSG
    had not shot for 15 minutes. That is one match, so this describes the play and changes no chance.
    """
    rows = [r for r in rows if r.get("laga")==rows[0].get("laga")] if rows else []
    now = minute_of(rows[0].get("menit")) if rows else None
    names = [rows[0].get(k) for k in ("nama_1","nama_2")] if rows else []
    try:
        score = [int(n) for n in rows[0]["skor"].split("-")]
    except (KeyError,IndexError,ValueError,AttributeError):
        return None
    if now is None or len(score)!=2 or not all(names) or rows[0].get("tim_a") not in names or names[0]==names[1]:
        return None
    if score[0]==score[1]:
        return ""
    a = names.index(rows[0]["tim_a"])           # where team a stands on the board
    ahead = "a" if score[a]>score[1-a] else "b"
    behind = "b" if ahead=="a" else "a"
    old = next((r for r in rows if (m := minute_of(r.get("menit"))) is not None and now-FADE-5<=m<=now-FADE),None)
    if old is None or old.get("tim_a")!=rows[0]["tim_a"]:
        return None
    def more(field):
        before,after_ = number(old.get(field)),number(rows[0].get(field))
        return None if None in (before,after_) or after_<before else int(after_-before)
    shots,threats = more(f"tembakan_{ahead}_laga"),more(f"tembakan_{behind}_laga")
    lost,won = more(f"potong_operan_{behind}_laga"),more(f"potong_operan_{ahead}_laga")
    if None in (shots,threats,lost,won):
        return None
    if shots or not (threats or lost-won>=2):
        return ""
    name = {k:names[a if k=="a" else 1-a] for k in "ab"}
    seen = [text for text,n in ((f"{name[behind]} menembak {threats}x",threats),(f"operannya dipotong {lost}x",lost)) if n]
    return f"{name[ahead]} tidak menembak dalam {FADE:.0f} menit, "+", ".join(seen)


def fading_text(row):
    return f"TIM UNGGUL KENDUR:  {row['kendur']}" if row.get("kendur") not in (None,"","TIDAK") else ""


def prediction_text(clock):
    minute = minute_of(clock)
    rest = another_goal(minute)
    if rest is None:
        return ""
    # Both sides, as "67% akan ada gol" was read as a promise.
    soon = f"  ·  dalam {SOON:.0f} menit ke depan {another_goal(minute,SOON)}%" if END-minute>SOON else ""
    return f"PELUANG sampai menit {END:.0f}:  ada gol lagi {rest}%, tidak ada gol {100-rest}%{soon}  (hanya dari sisa waktu)"
