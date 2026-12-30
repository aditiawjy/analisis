"""One readable page per session, built from the 15-second report log.

Run it on its own to rebuild a page: python ringkasan.py [analisis_..._15s.csv]
"""
import argparse
import csv
import os
from html import escape
from pathlib import Path

from defense_tracker import verdict
from shot_result import KINDS as RESULTS, result_text
from attack_grade import attack_grade
from defense_grade import grade, on_board
from official_stats import KINDS as SHOWN, WORDS

FOLDER = Path(__file__).with_name("rekaman")
KINDS = ("serangan","tak_pasti","sendiri")


def number(value):
    try:
        return float(value)
    except (TypeError,ValueError):
        return None


def counted(row):
    """All events counted so far; it only falls when the counters start again."""
    return sum(number(v) or 0 for f,v in row.items() if f and f.endswith("_laga") and f.startswith(("tembakan_","bola_masuk_","pojok_")))


def sections(rows):
    """Split where the match or the locked team colours change."""
    groups = []
    for row in rows:
        key = row["laga"],row["warna_a"],row["warna_b"]
        if row["warna_a"]=="Tim A":
            continue
        if not groups or groups[-1][0]!=key:
            groups.append((key,[]))
        groups[-1][1].append(row)
    return [part for _,part in groups]


def analyse(rows):
    """Totals for one match. Unknown stays unknown, never zero."""
    colours = rows[0]["warna_a"],rows[0]["warna_b"]
    names = list(colours)
    for row in rows:
        for i,key in enumerate(("tim_a","tim_b")):
            if row[key] and row[key]!=colours[i]:
                names[i] = f"{colours[i]} ({row[key]})"
    active = [r for r in rows if r["pola"]!="JEDA"]
    runs = [sum(number(r["gelombang_"+k]) or 0 for r in active) for k in "ab"]
    measured = sum(number(r["gelombang_a"]) is not None for r in active)

    # The counters restart when the teams are recognised again.
    banked = dict.fromkeys((f"{kind}_{k}" for kind in KINDS for k in "ab"),0)
    current,total,moments = dict(banked),0,[]
    resumed = ""
    for row in rows:
        now = number(row["bola_masuk_total_laga"]) or 0
        fresh = {key:int(number(row[f"bola_masuk_{key}_laga"]) or 0) for key in banked}
        if now<total:
            banked = {key:banked[key]+current[key] for key in banked}
            current = dict.fromkeys(current,0)
        # Counts taken over after a restart did not all happen in this row.
        taken,resumed = resumed!=(row.get("dilanjutkan_sejak") or ""),row.get("dilanjutkan_sejak") or ""
        if taken and resumed:
            banked = dict.fromkeys(banked,0)        # they hold the earlier counts already
        for i,k in enumerate("ab" if not (taken and resumed) else ""):
            for _ in range(fresh["serangan_"+k]-current["serangan_"+k]):
                moments.append((row["waktu"],row["menit"],i))
        current,total = fresh,now
    entries = {key:banked[key]+current[key] for key in banked}
    since = [row.get("dilanjutkan_sejak") or "" for row in rows]
    whole = rows[max((i for i,s in enumerate(since) if s and (i==0 or s!=since[i-1])),default=0):]
    attacks = [breakthrough(whole,k) for k in "ab"]
    shots = [shots_seen(whole,k) for k in "ab"]
    results = [results_seen(whole,k) for k in "ab"]
    grades = [grade_seen(whole,k) for k in "ab"]
    pushes = [attack_seen(whole,k) for k in "ab"]
    names_seen = [players_seen(whole,k) for k in "ab"]

    players = {}
    for field in ("pemain_masuk","masuk_tanpa_bola"):
        for k in "ab":
            values = [number(r[f"{field}_{k}_30s"]) for r in rows if int(float(r["detik"]))%30==0]
            values = [v for v in values if v is not None]
            players[f"{field}_{k}"] = int(sum(values)) if values else None

    minutes = [(r["waktu"],r["menit"],r["keterbukaan_60s"],number(r["skor_keterbukaan_60s"]))
               for r in rows if int(float(r["detik"]))%60==0]
    scored = [m for m in minutes if m[3] is not None]
    swings = [r.get("saling_serang_60s") for r in rows if int(float(r["detik"]))%60==0]     # not in older logs
    motion = [number(r["gerak_pct"]) or 0 for r in active]
    control = [number(r["kontrol_pct"]) or 0 for r in active]
    pauses = {}
    for row in rows:
        for part in filter(None,row["alasan_jeda"].split("; ")):
            name,_,seconds = part.rpartition(" ")
            pauses[name] = pauses.get(name,0)+(number(seconds.rstrip("d")) or 0)
    result = dict(resumed=resumed,names=names,start=rows[0]["waktu"],end=rows[-1]["waktu"],seconds=15*len(rows),
                  runs=runs,entries=entries,attacks=attacks,shots=shots,results=results,aimed=[aimed_seen(whole,k) for k in "ab"],cuts=[cuts_seen(whole,k) for k in "ab"],said=said_by_game(whole),form=names_seen,marks=[marks_seen(whole,k) for k in "ab"],deeds=[deeds_seen(whole,k) for k in "ab"],grades=grades,pushes=pushes,keepers=keepers_seen(whole),ways=[whole[-1].get(f"pola_tembakan_{k}") or "" for k in "ab"],moments=moments,players=players,minutes=minutes,scored=scored,swings=list(filter(None,swings)),
                  motion=sum(motion)/len(motion) if motion else 0,
                  control=sum(control)/len(control) if control else 0,
                  measured=measured,active=len(active),pauses=pauses,
                  score=next((r["skor"] for r in reversed(rows) if r["skor"]),""),
                  board=next(((r["nama_1"],r["nama_2"]) for r in reversed(rows) if r["nama_1"] and r["nama_2"]),None),
                  clocks=[r["menit"] for r in rows if r["menit"]])
    share = len(active)/len(rows)
    result["trust"] = ("BAIK" if result["motion"]>=70 and result["control"]>=50 and share>=.6 else
                       "SEDANG" if result["motion"]>=60 and share>=.5 else "RENDAH")
    return result


def shots_seen(rows,k):
    """All shots and the close ones; older logs have neither."""
    if f"tembakan_{k}_laga" not in rows[0]:
        return None
    totals = []
    for field in (f"tembakan_{k}_laga",f"tembakan_dekat_{k}_laga"):
        total = last = 0
        for row in rows:
            n = int(number(row[field]) or 0)
            total,last = total+(n-last if n>=last else n),n
        totals.append(total)
    return totals


def grade_seen(rows,k):
    """The verdict on the defence of team k and its reasons, or None in older logs."""
    if f"bola_hilang_belakang_{k}" not in rows[0]:
        return None
    rival = "b" if k=="a" else "a"
    whole = f"serangan_lengkap_{rival}" in rows[0]      # not in older logs
    return grade(*(summed(rows,field) for field in (
        f"serangan_lengkap_{rival}" if whole else f"serangan_dicoba_{rival}",
        f"sampai_kotak_{rival}" if whole else f"serangan_masuk_{rival}",f"tembakan_{rival}_laga",
        f"bola_hilang_belakang_{k}",f"lawan_bebas_di_kotak_{k}",f"kebobolan_{k}",f"bek_ketinggalan_{k}")),
        rows[-1].get(f"pertahanan_{k}_laga") or "",*on_board(rows[-1],rival))


def summed(rows,field):
    """A count for the whole match, also when it started again halfway. 0 in logs without it.

    One count may fall a little when a shot is judged again. Only when most of
    all counts are gone did they start again.
    """
    sizes = [counted(row)+sum(number(row.get(f"{name}_{k}") or "") or 0 for k in "ab" for name in
                              ("serangan_dicoba","bola_hilang_belakang","lawan_bebas_di_kotak")) for row in rows]
    ends = [row for row,a,b in zip(rows,sizes,sizes[1:]) if b<a/2]
    return sum(int(number(row.get(field) or "") or 0) for row in (*ends,rows[-1]))


def attack_seen(rows,k):
    """The verdict on the attack of team k, its reasons and its way of attacking; None in older logs."""
    if f"serangan_lengkap_{k}" not in rows[0]:
        return None
    rival = "b" if k=="a" else "a"
    word,reasons = attack_grade(*(summed(rows,field) for field in (
        f"serangan_lengkap_{k}",f"sampai_kotak_{k}",f"tembakan_{k}_laga",f"tembakan_tepat_{k}_laga",
        f"kebobolan_{rival}")),rows[-1][f"serangan_{k}_laga"],*on_board(rows[-1],k))
    return word,reasons,next((r[f"pola_serangan_{k}"] for r in reversed(rows) if r[f"pola_serangan_{k}"]),"")


def results_seen(rows,k):
    """What became of the shots, or None in older logs."""
    if f"tembakan_tak_jelas_{k}_laga" not in rows[0]:
        return None
    ends = [row for row,after in zip(rows,rows[1:]) if any(
        int(number(after[f"tembakan_{q}_laga"]) or 0)<int(number(row[f"tembakan_{q}_laga"]) or 0) for q in "ab")]
    return result_text({f"tembakan_{kind}_{k}_laga":sum(int(number(row[f"tembakan_{kind}_{k}_laga"]) or 0)
                                                        for row in ends+rows[-1:]) for kind in RESULTS},k)


def aimed_seen(rows,k):
    """Shots on target, off target, caught and parried by the keeper of team k, corners; None in older logs."""
    if f"pojok_{k}_laga" not in rows[0]:
        return None
    rival = "b" if k=="a" else "a"
    totals = []
    for field in (f"tembakan_tepat_{k}",f"tembakan_melenceng_{k}",f"tembakan_ditangkap_{rival}",f"tembakan_ditepis_{rival}",f"pojok_{k}"):
        values = [int(number(row[field+"_laga"]) or 0) for row in rows]
        ends = [a for a,b in zip(values,values[1:]) if b==0<a]       # the counters started again
        totals.append(sum(ends)+values[-1])
    return totals


def cuts_seen(rows,k):
    """How many passes of the rival team k cut off, or None in older logs."""
    if f"potong_operan_{k}_laga" not in rows[0]:
        return None
    values = [int(number(row[f"potong_operan_{k}_laga"]) or 0) for row in rows]
    return sum(a for a,b in zip(values,values[1:]) if b==0<a)+values[-1]


def said_by_game(rows):
    """What the game itself showed last: title, number of team a, number of team b. Empty in older logs."""
    last = next((r for r in reversed(rows) if r["nama_1"] and r["tim_a"] in (r["nama_1"],r["nama_2"])),None)
    if last is None or "resmi_pojok_1" not in last:
        return []
    sides = (1,2) if last["tim_a"]==last["nama_1"] else (2,1)
    found = []
    for name in SHOWN:
        values = [last[f"resmi_{name}_{i}"] for i in sides]
        if all(values):
            minute = last[f"resmi_{name}_menit"]
            found.append((f"{WORDS[name].capitalize()}, angka resmi gim"+(f" di menit {escape(minute)}" if minute else ""),
                          *(escape(v)+"%"*SHOWN[name][1] for v in values)))
    return found


def players_seen(rows,k):
    """The players in form and those who struggled at the end, in words."""
    if f"pemain_bagus_{k}" not in rows[0]:
        return None
    fields = [f"pemain_{word}_{team}" for team in "ab" for word in ("bagus","kurang")]
    sizes = [counted(row) for row in rows]
    # Counters that started again near the end say nothing about the players yet.
    end = len(rows)
    for i in range(len(rows)-1,0,-1):
        if any(row[f] for row in rows[i:end] for f in fields):
            break
        if sizes[i]<sizes[i-1]/2:
            end = i
    return [next((row[f"pemain_{word}_{k}"] for row in reversed(rows[:end]) if row["pola"]!="JEDA"),"") for word in ("bagus","kurang")]


DID = (("tembakan","Tembakan per pemain"),("dipotong","Operannya dipotong lawan"),("memotong","Memotong operan lawan"),("mematikan","Mematikan penyerang lawan"))


def deeds_seen(rows,k):
    """Who shot, whose passes were cut off and by whom, as last counted; None in older logs."""
    if f"pemain_tembakan_{k}" not in rows[0]:
        return None
    return [next((row[f"pemain_{what}_{k}"] for row in reversed(rows) if row.get(f"pemain_{what}_{k}")),"") for what,_ in DID]


def marks_seen(rows,k):
    """Everybody of a team with his mark, as last counted; None in older logs."""
    if f"pemain_nilai_{k}" not in rows[0]:
        return None
    return next((row[f"pemain_nilai_{k}"] for row in reversed(rows) if row[f"pemain_nilai_{k}"]),"")


def breakthrough(rows,k):
    """Attacks tried, those reaching the box, and typical time and defenders."""
    if f"serangan_dicoba_{k}" not in rows[0]:
        return None
    parts,last = [],0
    for row in rows:
        tried = int(number(row[f"serangan_dicoba_{k}"]) or 0)
        if tried<last or not parts:
            parts.append(None)
        parts[-1],last = row,tried
    result = [sum(int(number(r[f"serangan_{field}_{k}"]) or 0) for r in parts) for field in ("dicoba","masuk")]
    for field in ("detik_ke_kotak","bek_menghadang"):
        known = [(number(r[f"{field}_{k}"]),number(r[f"serangan_masuk_{k}"]) or 0) for r in parts]
        known = [(v,n) for v,n in known if v is not None and n]
        result.append(sum(v*n for v,n in known)/sum(n for _,n in known) if known else None)
    return result


def push_verdict(d):
    """Name the attacks that stand out, good or bad."""
    if None in (d.get("pushes") or (None,)):
        return ""
    return " ".join(f"Serangan {name} {word.lower()}{f' ({way})' if way else ''}: {', '.join(why)}."
                    for name,(word,why,way) in zip(d["names"],d["pushes"]) if word in ("TAJAM","TUMPUL"))


def keepers_seen(rows):
    """The last verdict on both keepers with its reason; empty in older logs."""
    return [(rows[-1].get(f"kiper_nilai_{k}") or "",rows[-1].get(f"kiper_alasan_{k}") or "") for k in "ab"]


def keeper_verdict(d):
    """Name the keepers who stand out, good or bad."""
    return " ".join(f"Kiper {name} {word.lower()}: {why}." for name,(word,why) in zip(d["names"],d.get("keepers") or ())
                    if word in ("BAGUS","JELEK"))


def ways_verdict(d):
    """How the shots of each team came about, when that was seen."""
    return " ".join(f"Tembakan {name}: {ways}." for name,ways in zip(d["names"],d.get("ways") or ()) if ways)


def goals_html(goals):
    """Every goal of this session with the way it came about."""
    items = "".join(f"<li>{escape(g.get('nama_1') or '')} {escape(g['skor'])} {escape(g.get('nama_2') or '')}"
                    f"{' (menit '+escape(g['menit'])+')' if g.get('menit') else ''}: gol {escape(g.get('pencetak') or 'belum pasti')}, "
                    f"{escape(g['cara_gol'] or 'gerakannya tidak terbaca')}</li>" for g in goals if g.get("cara_gol") is not None)
    return f"<section><h2>Bagaimana gol terjadi</h2><ul>{items}</ul></section>" if items else ""


def defence_verdict(d):
    """Name the defence that lets attacks through, or say nothing."""
    if all(d["grades"]):
        return " ".join(f"Pertahanan {name} {word.lower()}: {', '.join(why)}."
                        for name,(word,why) in zip(d["names"],d["grades"]) if word in ("KUAT","RAPUH"))
    texts = []
    for i,data in enumerate(d["attacks"]):
        state = verdict(*data) if data else ""
        if state in ("MUDAH","SULIT"):
            texts.append(f"Pertahanan {d['names'][1-i]} {state.lower()} ditembus.")
    return " ".join(texts)


def attack_verdict(d):
    a,b = d["runs"]
    ea,eb = d["entries"]["serangan_a"],d["entries"]["serangan_b"]
    if d["measured"]<4 or a+b<6:
        return "Belum cukup data untuk menilai siapa yang lebih banyak menyerang."
    i = int(b>a)
    lead = max(a,b)/(a+b)
    box = (ea-eb)*(1 if i==0 else -1)
    if lead>=.6 and box>=-1:
        return f"{d['names'][i]} lebih banyak menyerang."
    if lead>=.6:
        return (f"{d['names'][i]} lebih sering maju, tetapi {d['names'][1-i]} lebih sering "
                "memasukkan bola ke kotak lawan.")
    if abs(ea-eb)>=2:
        return f"Gerak maju seimbang, tetapi {d['names'][int(eb>ea)]} lebih sering memasukkan bola ke kotak lawan."
    return "Kedua tim hampir sama banyak menyerang."


def openness_verdict(d):
    if len(d["scored"])<2:
        return "Belum cukup data untuk menilai terbuka atau tertutup."
    mean = sum(m[3] for m in d["scored"])/len(d["scored"])
    state = "terbuka" if mean>=65 else "sedang" if mean>=35 else "tertutup"
    return f"Permainan rata-rata {state} ({mean:.0f} dari 100)."


def exchange_verdict(d):
    """How much of the match went from one end to the other."""
    swings = d.get("swings") or ()
    seen = [s for s in swings if s!="TIDAK"]
    if not seen:
        return ""
    fast = seen.count("CEPAT")
    return (f"Saling serang di {len(seen)} dari {len(swings)} menit yang terbaca"
            +(f", {fast} di antaranya cepat." if fast else "."))


def chart(d):
    """One column per minute. Gaps are minutes that could not be read."""
    if not d["scored"]:
        return ""
    n,plot,left,top = len(d["minutes"]),150,34,12
    step = max(6,min(34,600/n))
    width = left+step*n+100
    y = lambda v:top+plot*(1-v/100)
    parts = [f'<svg viewBox="0 0 {width:.0f} {top+plot+26}" style="max-width:{width:.0f}px" role="img" '
             'aria-label="Skor keterbukaan per menit">']
    for v in (0,50,100):
        parts.append(f'<line class="grid" x1="{left}" x2="{left+step*n:.1f}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                     f'<text class="tick" x="{left-6}" y="{y(v)+4:.1f}" text-anchor="end">{v}</text>')
    every = max(1,round(70/step))
    for i,(clock,minute,state,score) in enumerate(d["minutes"]):
        x = left+step*i
        what = f"{clock[:5]}"+(f" (menit {minute})" if minute else "")
        tip = f"{what}: "+(f"{state}, {score:.0f} dari 100" if score is not None else "tidak terbaca")
        if score is not None:
            bar = min(24,step-2)
            h = max(1.,plot*score/100)
            r = min(4,bar/2,h)
            bx = x+(step-bar)/2
            parts.append(f'<path class="bar" d="M{bx:.1f} {y(0):.1f}v{-(h-r):.1f}q0 {-r:.1f} {r:.1f} {-r:.1f}'
                         f'h{bar-2*r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}v{h-r:.1f}z"/>')
        parts.append(f'<rect class="hit" x="{x:.1f}" y="{top}" width="{step:.1f}" height="{plot}" '
                     f'data-tip="{escape(tip)}"><title>{escape(tip)}</title></rect>')
        if i%every==0:
            parts.append(f'<text class="tick" x="{x+step/2:.1f}" y="{top+plot+18}" text-anchor="middle">{escape(clock[:5])}</text>')
    for v,name in ((65,"Terbuka, 65"),(35,"Tertutup, 35")):
        parts.append(f'<line class="limit" x1="{left}" x2="{left+step*n:.1f}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                     f'<text class="tick" x="{left+step*n+6:.1f}" y="{y(v)+4:.1f}">{name}</text>')
    return "".join(parts)+"</svg>"


def length(seconds):
    return f"{seconds//60:.0f} menit" if seconds>=60 else f"{seconds:.0f} detik"


def section_html(d,index,many):
    a,b = map(escape,d["names"])
    e,p = d["entries"],d["players"]
    show = lambda v:"tidak terbaca" if v is None else str(v)
    head = f"{a} lawan {b}"
    facts = [f"{d['start'][:5]} sampai {d['end'][:5]} ({length(d['seconds'])} dipantau)"]
    if d["resumed"]:
        facts.append(f"hitungan dilanjutkan sejak {escape(d['resumed'])}")
    if d["score"]:
        facts.append("Skor terakhir "+(f"{escape(d['board'][0])} {escape(d['score'])} {escape(d['board'][1])}"
                                       if d["board"] else escape(d["score"])))
    if d["clocks"]:
        facts.append(f"menit {escape(d['clocks'][0])} sampai {escape(d['clocks'][-1])}")
    rows = [("Gerakan maju bersama",f"{d['runs'][0]:.0f}",f"{d['runs'][1]:.0f}"),
            ("Bola masuk kotak lawan dari serangan",e["serangan_a"],e["serangan_b"]),
            ("Bola masuk kotak lawan, belum pasti serangan",e["tak_pasti_a"],e["tak_pasti_b"]),
            ("Main bola di kotak sendiri",e["sendiri_a"],e["sendiri_b"]),
            ("Pemain masuk kotak lawan",show(p["pemain_masuk_a"]),show(p["pemain_masuk_b"])),
            ("Yang pasti masuk tanpa bola",show(p["masuk_tanpa_bola_a"]),show(p["masuk_tanpa_bola_b"]))]
    if all(d["results"]) and all(d["shots"]) and any(n for n,_ in d["shots"]):
        rows[2:2] = [("Hasil tembakan",*d["results"])]
    if all(d["aimed"]):
        x,y = d["aimed"]
        rows[2:2] = [("Tembakan tepat sasaran",x[0],y[0]),("Tembakan melenceng",x[1],y[1]),
                     ("Kiper menangkap",x[2],y[2]),("Kiper menepis",x[3],y[3]),("Sepak pojok",x[4],y[4])]
    if None not in d["cuts"]:
        rows += [("Interception, operan lawan yang dipotong",*d["cuts"])]
    if all(d["form"]):
        rows += [(title,*(escape(f[i]) or "belum ada yang menonjol" for f in d["form"]))
                 for i,title in enumerate(("Pemain bagus (perkiraan)","Pemain kurang (perkiraan)"))]
    if None not in d["marks"]:
        rows += [("Nilai semua pemain (perkiraan)",*(escape(text) or "belum cukup terlihat" for text in d["marks"]))]
    if None not in d["deeds"]:
        rows += [(title,*(escape(f[i]) or "belum terlihat" for f in d["deeds"])) for i,(_,title) in enumerate(DID)]
    if all(d["shots"]):
        rows[2:2] = [("Tembakan yang terlihat",*(f"{n}{f' ({near} dari dekat)' if near else ''}" for n,near in d["shots"]))]
    if all(d["attacks"]):
        words = {"MUDAH":"mudah","SEDANG":"sedang","SULIT":"sulit","":"belum cukup data"}
        x,y = d["attacks"]
        rows[1:1] = [("Serangan sampai ke kotak lawan",*(f"{v[1]} dari {v[0]}" for v in (x,y))),
                     ("Lama dari tengah sampai kotak",*("tidak terbaca" if v[2] is None else f"{v[2]:.0f} detik" for v in (x,y))),
                     ("Bek lawan yang masih menghadang",*("tidak terbaca" if v[3] is None else f"{v[3]:.0f}" for v in (x,y))),
                     ("Menembus pertahanan lawan",*(words[verdict(*v)] for v in (x,y)))]
    table = "".join(f"<tr><th scope='row'>{t}</th><td>{x}</td><td>{y}</td></tr>" for t,x,y in d["said"]+rows)
    paused = sum(d["pauses"].values())
    reasons = ", ".join(f"{escape(k.lower())} {length(v)}" for k,v in
                        sorted(d["pauses"].items(),key=lambda i:-i[1])[:3] if v>=5)
    trust = {"BAIK":"Hasil di atas bisa dijadikan pegangan.",
             "SEDANG":"Gambaran umumnya bisa dipakai, angka kecilnya belum tentu tepat.",
             "RENDAH":"Banyak yang tidak terbaca. Anggap hasil di atas sebagai perkiraan kasar."}[d["trust"]]
    moments = ""
    if d["moments"]:
        items = "".join(f"<li>{escape(t[:5])}{f' (menit {escape(m)})' if m else ''}: bola masuk kotak "
                        f"{escape(d['names'][1-i])}</li>" for t,m,i in d["moments"][:15])
        extra = f"<p class='soft'>dan {len(d['moments'])-15} lagi</p>" if len(d["moments"])>15 else ""
        moments = f"<h3>Serangan yang masuk kotak</h3><ul>{items}</ul>{extra}"
    figure = chart(d)
    if figure:
        cells = "".join(f"<tr><td>{escape(t[:5])}</td><td>{escape(m) or '-'}</td><td>{escape(s)}</td>"
                        f"<td>{'-' if v is None else f'{v:.0f}'}</td></tr>" for t,m,s,v in d["minutes"])
        figure = ("<h3>Terbuka atau tertutup, per menit</h3>"
                  f"<div class='chart'>{figure}</div><p class='soft'>Tempat kosong berarti menit itu tidak terbaca atau jeda.</p>"
                  f"<details><summary>Lihat sebagai tabel</summary><table><thead><tr><th>Jam</th><th>Menit</th>"
                  f"<th>Keadaan</th><th>Skor</th></tr></thead><tbody>{cells}</tbody></table></details>")
    title = f"Bagian {index}: {head}" if many else head
    return f"""<section><h2>{title}</h2><p class="soft">{' · '.join(facts)}</p>
<p class="verdict">{escape(attack_verdict(d))} {escape(openness_verdict(d))} {escape(exchange_verdict(d))} {escape(push_verdict(d))} {escape(defence_verdict(d))} {escape(keeper_verdict(d))} {escape(ways_verdict(d))}</p>
<p><strong>Kepercayaan data: {d['trust'].lower()}.</strong> {trust}</p>
<table><thead><tr><th></th><th>{a}</th><th>{b}</th></tr></thead><tbody>{table}</tbody></table>
{figure}{moments}
<h3>Seberapa banyak yang terbaca</h3>
<ul><li>Gerak pemain terbaca {d['motion']:.0f}% dari waktu main</li>
<li>Pemegang bola diketahui {d['control']:.0f}% dari waktu main</li>
<li>Jeda {length(paused)}{f' ({reasons})' if reasons else ''}</li></ul></section>"""


STYLE = """:root{color-scheme:light dark;--bg:#fff;--text:#191919;--soft:#666;--line:#e3e3e3;--series:#257de0}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--text:#efefef;--soft:#9c9c9c;--line:#383838;--series:#338ced}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 "Segoe UI",system-ui,sans-serif}
main{max-width:760px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:22px;margin:0}
h3{font-size:16px;margin:28px 0 6px}section{padding:28px 0;border-top:1px solid var(--line);margin-top:24px}
.soft{color:var(--soft);margin:4px 0;font-size:14px}.verdict{font-size:20px;line-height:1.4;font-weight:600;margin:16px 0 8px}
table{border-collapse:collapse;width:100%;margin-top:12px}th,td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;padding-left:0}tbody th{font-weight:400}ul{margin:6px 0;padding-left:20px}
.chart{overflow-x:auto}svg{width:100%;height:auto;display:block}.grid{stroke:var(--line)}.limit{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
.bar{fill:var(--series)}.tick{fill:var(--soft);font-size:11px}.hit{fill:transparent}.hit:hover{fill:var(--text);fill-opacity:.08}
summary{cursor:pointer;color:var(--soft);font-size:14px}#tip{position:fixed;display:none;pointer-events:none;background:var(--text);color:var(--bg);padding:4px 8px;border-radius:4px;font-size:13px}"""
SCRIPT = """const tip=document.getElementById('tip');document.querySelectorAll('.hit').forEach(h=>{h.querySelector('title').remove();
h.addEventListener('mousemove',e=>{tip.textContent=h.dataset.tip;tip.style.display='block';tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=e.clientY-34+'px'});
h.addEventListener('mouseleave',()=>tip.style.display='none')})"""


def page(rows,date="",goals=()):
    parts = sections(rows)
    # A wrong first guess of the kits lasts only a few reports.
    kept = [p for p in parts if len(p)>=4 and any(r["pola"]!="JEDA" for r in p)]
    body = "".join(section_html(analyse(p),i,len(kept)>1) for i,p in enumerate(kept,1))
    notes = []
    if len(kept)>1:
        notes.append("Dibagi menjadi beberapa bagian karena pertandingan atau warna tim yang dikenali berubah.")
    skipped = sum(len(p) for p in parts if p not in kept)
    if skipped:
        notes.append(f"{length(15*skipped)} tidak dimasukkan karena terlalu singkat atau jeda terus.")
    if not kept:
        body = "<section><p class='verdict'>Belum ada pertandingan yang cukup terbaca.</p><p>Perlu paling sedikit 1 menit permainan dengan kedua tim dikenali.</p></section>"
    note = "".join(f"<p class='soft'>{n}</p>" for n in notes)
    return (f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Ringkasan pertandingan</title><style>{STYLE}</style></head><body><main><h1>Ringkasan pertandingan</h1>"
            f"<p class='soft'>{escape(date)}</p>{note}{body}{goals_html(goals)}</main><div id='tip'></div><script>{SCRIPT}</script></body></html>")


def write(log):
    """Build the page next to a *_15s.csv log and return its path."""
    log = Path(log)
    with log.open(newline="",encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    needed = {"warna_a","keterbukaan_60s","bola_masuk_serangan_a_laga","pemain_masuk_a_30s"}
    if rows and not needed<=set(rows[0]):
        raise ValueError("Catatan ini dibuat versi lama dan tidak punya data yang diperlukan")
    stem = log.stem.removesuffix("_15s")
    digits = stem.split("_")
    date = ""
    if len(digits)>1 and digits[1].isdigit() and len(digits[1])==8:
        date = f"{digits[1][6:]}/{digits[1][4:6]}/{digits[1][:4]}"
    target = log.with_name(stem+"_ringkasan.html")
    scored,goals = log.with_name(stem+"_gol.csv"),[]
    if scored.exists():
        with scored.open(newline="",encoding="utf-8-sig") as file:
            goals = list(csv.DictReader(file))
    target.write_text(page(rows,date,goals),encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description="Buat halaman ringkasan dari catatan pertandingan.")
    parser.add_argument("catatan",nargs="?",help="File analisis_..._15s.csv. Kosongkan untuk yang terbaru.")
    args = parser.parse_args()
    log = Path(args.catatan) if args.catatan else max(FOLDER.glob("*_15s.csv"),key=os.path.getmtime,default=None)
    if log is None or not log.is_file():
        raise SystemExit("Catatan pertandingan tidak ditemukan.")
    try:
        target = write(log)
    except ValueError as error:
        raise SystemExit(str(error))
    print(f"Ringkasan: {target}")
    if hasattr(os,"startfile"):
        os.startfile(target)


if __name__ == "__main__":
    main()
