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


def prediction_text(clock):
    minute = minute_of(clock)
    rest = another_goal(minute)
    if rest is None:
        return ""
    # Both sides, as "67% akan ada gol" was read as a promise.
    soon = f"  ·  dalam {SOON:.0f} menit ke depan {another_goal(minute,SOON)}%" if END-minute>SOON else ""
    return f"PELUANG sampai menit {END:.0f}:  ada gol lagi {rest}%, tidak ada gol {100-rest}%{soon}  (hanya dari sisa waktu)"
