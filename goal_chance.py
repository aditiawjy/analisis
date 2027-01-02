"""The chance that the match on screen gets another goal, from how often goals fell in the logs.

79 goals in 3030 watched match minutes, spread evenly after the first quarter of an hour. Shots,
openness, tempo and the goals so far were tested on the next 15 minutes and guessed no better than
this one rate, so they are left out. cek_peluang.py compares it with what happened.
"""
from math import exp
from statistics import mean

RATE = 79/3030      # goals a match minute, both teams together
END = 93.           # added time counts too: the middle of the last minute seen in 21 matches watched beyond 90
SOON = 15.
FADE = 15.          # match minutes without a shot of the side in front
EVEN = 2.           # shots each side starts with when the chance is shared, so 1-0 says little
FEW,WATCHED = 3,20.  # fewer shots than this say little about aim; match minutes watched before few shots mean much
LATE,MANY = 60.,6     # match minute from which the signs are counted; shots of one side
OPENED,FEWER = 40.,4  # a match first read after this minute, and the shots that count as many then
ENOUGH = 3            # of the four signs before the window says so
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


def board_of(row):
    """The names and goals on the board and the place of team a there, or None when any is unknown."""
    names = [row.get(k) for k in ("nama_1","nama_2")]
    try:
        score = [int(n) for n in row["skor"].split("-")]
    except (KeyError,ValueError,AttributeError):
        return None
    if len(score)!=2 or not all(names) or names[0]==names[1] or row.get("tim_a") not in names:
        return None
    return names,score,names.index(row["tim_a"])


def goalless(rows):
    """Why each side without a goal has none so far: text, "" for nothing to say, None when it cannot be told.

    rows are the reports of the match, the newest first. This adds up the shots that were seen. It
    explains the score and says nothing about the next goal.
    """
    rows = [r for r in rows if r.get("laga")==rows[0].get("laga")] if rows else []
    board = board_of(rows[0]) if rows else None
    if board is None:
        return None
    names,score,a = board
    minutes = [m for r in rows if (m := minute_of(r.get("menit"))) is not None]
    watched = max(minutes)-min(minutes) if minutes else 0
    parts = []
    for k,place in (("a",a),("b",1-a)):
        if score[place]:
            continue
        shots,caught,tipped,wide = (number(rows[0].get(f"tembakan_{key}{k}_laga")) for key in ("","ditangkap_","ditepis_","melenceng_"))
        if None in (shots,caught,tipped,wide):
            return None
        shots,saved,wide = int(shots),int(caught+tipped),int(wide)
        why = ""
        if shots<FEW:
            # A side seen for a short while had no time to shoot.
            if watched>=WATCHED:
                why = f"baru {shots} tembakan terbaca" if shots else "belum ada tembakan terbaca"
        elif saved>=3 and 2*saved>=shots:
            why = f"ditahan kiper {names[1-place]}, {saved} dari {shots} tembakan"
        elif 2*wide>=shots:
            why = f"{wide} dari {shots} tembakan melenceng"+(f", {saved} ditahan kiper" if saved else "")
        if why:
            parts.append((place,f"{names[place]} {why}"))
    return "  |  ".join(text for _,text in sorted(parts))


def goalless_text(row):
    return f"BELUM GOL:  {row['belum_gol']}" if row.get("belum_gol") not in (None,"","TIDAK") else ""


def fading(rows):
    """The side in front that stopped attacking while the other one threatens: text, "" for no, None when it cannot be told.

    rows are the reports of the match, the newest first. PSG - RSO went from 3-0 to 3-2 after PSG
    had not shot for 15 minutes. That is one match, so this describes the play and changes no chance.
    """
    rows = [r for r in rows if r.get("laga")==rows[0].get("laga")] if rows else []
    now = minute_of(rows[0].get("menit")) if rows else None
    board = board_of(rows[0]) if rows else None
    if now is None or board is None:
        return None
    names,score,a = board
    if score[0]==score[1]:
        return ""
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


def by_side(row):
    """Percent chance that each side scores (again) before the end, in the order of the board, or None.

    The rate of both together is shared by the shots seen so far. Of 23 goals 16 went to the side
    with more shots (70%), and in matches left out of the fit this guessed the scorer better than
    half and half (log loss .635 against .693, 30 goals). Corners and entries into the box did not.
    """
    minute,board = minute_of(row.get("menit")),board_of(row)
    shots = [number(row.get(f"tembakan_{k}_laga")) for k in "ab"]
    if board is None or None in shots:
        return None
    return shared(minute,shots[::-1] if board[2] else shots)


def shared(minute,shots):
    """The chance of each side by its shots, None outside the match."""
    if minute is None or not 0<=minute<END:
        return None
    return [round(100*(1-exp(-RATE*(END-minute)*(n+EVEN)/(sum(shots)+2*EVEN)))) for n in shots]


def team_chances(row):
    """The same by team a and b, {} when it is not known. Which of them is which on the board does not matter.

    SCO - NOR, 2 January 2027: neither had been seen before, and no player got a chance all match.
    """
    shots = [number(row.get(f"tembakan_{k}_laga")) for k in "ab"]
    sides = None if None in shots else shared(minute_of(row.get("menit")),shots)
    return {} if sides is None else dict(zip("ab",sides))


def sides_text(row):
    sides = by_side(row)
    if sides is None:
        return ""
    names,_,a = board_of(row)
    shots = [f"{number(row[f'tembakan_{k}_laga']):.0f}" for k in ("ba" if a else "ab")]
    return f"PELUANG PER TIM:  {names[0]} cetak gol lagi {sides[0]}%, {names[1]} {sides[1]}%  (dari tembakan terbaca {'-'.join(shots)})"


def many_shots(row):
    """Shots of one side that count as many: fewer when the match was opened in the second half.

    The first half was not seen then. In 42 such matches four shots came before more of the goals than
    six did, about as surely (2.1 to 2.4 times as often as without); two or three said hardly anything.
    """
    return FEWER if (number(row.get("dibaca_sejak_menit")) or 0)>OPENED else MANY


def four_signs(row):
    """The signs that speak for another goal: whether each is there, its text then, and the text for the window.

    None without a score. Chosen on 2 January 2027 from 66 logged matches, see late_signs.
    """
    try:
        first,second = map(int,row["skor"].split("-"))
    except (KeyError,ValueError,AttributeError):
        return None
    team = {k:row.get(f"tim_{k}") or f"tim {k.upper()}" for k in "ab"}
    shots = {k:number(row.get(f"tembakan_{k}_laga")) or 0 for k in "ab"}
    marks = {k:row.get(f"pertahanan_{k}_laga") or "" for k in "ab"}
    weak = [team[k] for k in "ab" if "RAPUH" in marks[k]]
    many = many_shots(row)
    best,tempo = max("ab",key=shots.get),number(row.get("indeks_tempo"))
    even = "skor imbang" if first==second else f"selisih {abs(first-second)} gol"
    fragile = f"pertahanan {' dan '.join(weak)} rapuh"
    return [(abs(first-second)<=1,even,even),
            (shots[best]>=many,f"{team[best]} {shots[best]:.0f}x menembak",
             f"tembakan {team['a']} {shots['a']:.0f}, {team['b']} {shots['b']:.0f} (perlu {many})"),
            (bool(weak),fragile,fragile if weak else "belum ada pertahanan rapuh" if all(marks.values()) else "pertahanan belum terbaca semua"),
            ((tempo or 0)>=SLOW,"tempo tidak lambat","tempo belum terbaca" if tempo is None else f"tempo {tempo:.0f} (perlu {SLOW:.0f})")]


def late_signs(row):
    """What speaks for another goal from minute 60 on, as short texts; None before that or without a score.

    Chosen on 2 January 2027 from 66 logged matches. With three or more, goals fell 3.9 times as often
    a match minute later, but only 1.1 times as often five minutes later: they mostly show an attack
    that is already on. So the percentages leave them out, and cek_peluang.py tests them on new matches.
    """
    minute,signs = minute_of(row.get("menit")),four_signs(row)
    if signs is None or minute is None or not LATE<=minute<END:
        return None
    return [text for there,text,_ in signs if there]


def of_play(rows):
    """The last report of play with the score of now. During a break the tempo is not measured."""
    now = rows[0] if rows else {}
    return next((r for r in list(rows)[:4] if r.get("pola")!="JEDA" and all(r.get(k)==now.get(k) for k in ("laga","skor"))),now)


def with_clock(rows):
    """The reports from the last one that showed the clock, which replays hide, as long as the score is the same."""
    rows = list(rows)
    for i,r in enumerate(rows[:4]):
        if any(r.get(k)!=rows[0].get(k) for k in ("laga","skor")):
            break
        if minute_of(r.get("menit")) is not None:
            return rows[i:]
    return rows


def late_text(rows):
    """The line for when the signs of a goal are fulfilled, "" for as long as they are not.

    rows are the reports, the newest first. Either side may score.
    """
    chance = another_goal(minute_of(rows[0].get("menit"))) if rows else None
    signs = late_signs(of_play(rows)) or ()
    if chance is None or len(signs)<ENOUGH:
        return ""
    return f"SINYAL GOL TERPENUHI ({len(signs)} dari 4):  {', '.join(signs)}  |  peluang ada gol lagi {chance}%  (masih diuji, bukan kepastian)"


def headline(rows):
    """One short line for the top of the windows, "" while the minute or the score is unknown. rows: the newest first."""
    rows = with_clock(rows)
    minute = minute_of(rows[0].get("menit")) if rows else None
    signs = four_signs(of_play(rows)) if rows else None
    if signs is None or another_goal(minute) is None:
        return ""
    if minute<LATE:
        return f"SINYAL GOL:  DINILAI MULAI MENIT {LATE:.0f}"
    there = sum(s[0] for s in signs)
    return f"SINYAL GOL {'TERPENUHI' if there>=ENOUGH else 'BELUM ADA'}   \u00b7   {there} DARI 4 TANDA"


def signs_text(rows):
    """Each of the four signs with a tick or a cross, so it can be seen what is missing."""
    rows = with_clock(rows)
    signs = four_signs(of_play(rows)) if rows else None
    if signs is None:
        return ""
    return "     ".join(f"{'\u2713' if there else '\u2717'} {text}" for there,_,text in signs)


def prediction_text(clock):
    minute = minute_of(clock)
    rest = another_goal(minute)
    if rest is None:
        return ""
    # Both sides, as "67% akan ada gol" was read as a promise.
    soon = f"  ·  dalam {SOON:.0f} menit ke depan {another_goal(minute,SOON)}%" if END-minute>SOON else ""
    return f"PELUANG sampai akhir laga:  ada gol lagi {rest}%, tidak ada gol {100-rest}%{soon}  (hanya dari sisa waktu)"
