"""One line per match, built from the 15-second report logs.

Run it on its own to rebuild everything and open the page: python rekap.py
"""
import csv
import io
import os
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
from statistics import mean, median

from name_plates import one_man
from official_stats import KINDS as SHOWN, spoken
from ringkasan import FOLDER, STYLE, counted, number
from scoreboard_reader import misread, whole


TABLE,PAGE,PLAYERS = "rekap_laga.csv","rekap_laga.html","rekap_pemain.csv"
DEEDS = {"tembakan":"Tembakan","dipotong":"Operannya dipotong","memotong":"Memotong operan","mematikan":"Mematikan penyerang"}
OFTEN = 5                           # matches of a team before its players' habits are more than chance
MOST = 15                           # players per table on the page
APART = timedelta(minutes=40)       # longest gap between two parts of one match
ENOUGH = 20                         # matches before anything is said about signs of goals
# Per team: name in the table, field in the log; {k} is the team, {r} its rival.
COUNTS = {"tembakan":"tembakan_{k}_laga","tepat":"tembakan_tepat_{k}_laga","dekat":"tembakan_dekat_{k}_laga",
          "melenceng":"tembakan_melenceng_{k}_laga","kiper_tangkap":"tembakan_ditangkap_{r}_laga",
          "kiper_tepis":"tembakan_ditepis_{r}_laga","pojok":"pojok_{k}_laga","masuk_kotak":"bola_masuk_serangan_{k}_laga",
          "potong_operan":"potong_operan_{k}_laga"}
SIGNS = {"tepat":"Tembakan tepat","dekat":"Tembakan dari dekat","pojok":"Sepak pojok","masuk_kotak":"Serangan masuk kotak",
         "potong_operan":"Interception",
         "terbuka":"Permainan terbuka","tempo":"Tempo"}
FIELDS = ["tanggal","mulai","selesai","tim_1","tim_2","skor_awal","skor_akhir","total_gol","menit_awal","menit_akhir","pantauan",
          *(f"{name}_{i}" for name in COUNTS for i in (1,2)),"terbuka","tempo","terbaca_pct",
          *(f"{name}_paruh_awal" for name in SIGNS),"gol_sesudahnya","catatan",
          *(f"resmi_{name}_{part}" for name in SHOWN for part in (1,2,"menit")),
          *(f"pemain_{what}_{i}" for what in DEEDS for i in (1,2))]


def minute(text):
    parts = text.lstrip("~").split(":")
    return int(parts[0])+int(parts[1])/60 if len(parts)==2 and all(p.isdigit() for p in parts) else None


def goals(row):
    parts = (row.get("skor") or "").split("-")
    return tuple(map(int,parts)) if len(parts)==2 and all(p.isdigit() for p in parts) else None


def parts_of(log):
    """Every match in one log: its names, rows with their time, and first and last score and minute."""
    with log.open(newline="",encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows or not {"laga","skor","nama_1","nama_2","tembakan_a_laga"}<=set(rows[0]):
        return []
    stamp = "_".join(log.stem.split("_")[1:3])
    try:
        begin = datetime.strptime(stamp,"%Y%m%d_%H%M%S")
    except ValueError:
        begin = datetime.fromtimestamp(log.stat().st_mtime)-timedelta(seconds=15*len(rows))
    groups = {}
    for row in rows:
        time = datetime.combine(begin.date(),datetime.strptime(row["waktu"],"%H:%M:%S").time())
        row["saat"] = time if time>=begin-timedelta(minutes=5) else time+timedelta(days=1)
        groups.setdefault(row["laga"],[]).append(row)
    found = []
    for part in groups.values():
        named = [(whole(r["nama_1"]),whole(r["nama_2"])) for r in part if r["nama_1"] and r["nama_2"]]
        scored = [g for g in map(goals,part) if g]
        clocks = [m for m in (minute(r["menit"]) for r in part) if m is not None]
        if named and scored and clocks:
            found.append(dict(names=max(set(named),key=named.count),rows=[part],first=scored[0],last=scored[-1],
                              clocks=clocks,logs=[log.name]))
    return found


def one_match(a,b):
    """Whether b goes on where a stopped: the program was restarted, or another match was watched in between."""
    return (all(x==y or misread(x,y) or misread(y,x) for x,y in zip(a["names"],b["names"]))
            and timedelta(0)<=b["rows"][0][0]["saat"]-a["rows"][-1][0]["saat"] and b["rows"][0][0]["saat"]-a["rows"][-1][-1]["saat"]<=APART
            and all(y>=x for x,y in zip(a["last"],b["first"])) and b["clocks"][0]>=a["clocks"][-1]-3)


def matches(logs):
    found = []
    for log in logs:
        for part in parts_of(log):
            old = next((m for m in reversed(found) if one_match(m,part)),None)
            if old is None:
                found.append(part)
                continue
            old["rows"] += part["rows"]
            old["clocks"] += part["clocks"]
            old["last"] = part["last"]
            old["logs"] += [name for name in part["logs"] if name not in old["logs"]]
    return found


def counters(parts):
    """All rows in order, with where the counters started again ("baru") or took the earlier counts over ("lanjut")."""
    marked = []
    for part in parts:
        before,resumed = None,""
        for row in part:
            size = counted(row)
            since = row.get("dilanjutkan_sejak") or ""
            mark = ""
            if since and since!=resumed:
                mark = "lanjut"
            elif before is None or size<before[0]/2 or row["warna_a"]=="Tim A"!=before[1]:
                mark = "baru"
            before,resumed = (size,row["warna_a"]),since
            marked.append((row,mark))
    return marked


def total(marked,value):
    """What a counter reached over the whole match. value: row -> count."""
    banked = now = 0
    for row,mark in marked:
        banked = 0 if mark=="lanjut" else banked+now if mark=="baru" else banked
        now = value(row)
    return banked+now


def average(rows,field):
    values = [v for v in (number(r.get(field)) for r in rows if r["pola"]!="JEDA") if v is not None]
    return round(mean(values)) if values else ""


def people(text):
    """Name, number (None in older logs) and count of everybody in a cell like KANE (9) 3; SILVA (10) 1."""
    found = (re.fullmatch(r"(.+?)(?: \((\d+)\))? (\d+)",part.strip()) for part in (text or "").split(";"))
    return [(m[1],int(m[2]) if m[2] else None,int(m[3])) for m in found if m]


def one_player(a,b):
    """Name and number of the same man of one team, although a name was read wrong."""
    alike = SequenceMatcher(None,a[0],b[0]).ratio()
    return alike>=.75 if None in (a[1],b[1]) else a[1]==b[1] and alike>=.5 or one_man((a[1],a[0]),(b[1],b[0]))


def players(lines):
    """Everybody's counts over all matches: team, name, matches and minutes of the team that were watched, and rates per 90."""
    teams,found = {},[]
    for q in lines:
        for i in (1,2):
            if not any(q[f"pemain_{what}_{k}"] for what in DEEDS for k in (1,2)):
                continue            # an older version did not keep names
            team = teams.setdefault(q[f"tim_{i}"],[0,0,Counter()])
            watched = max(0,int(q["menit_akhir"])-int(q["menit_awal"]))
            team[0] += 1
            team[1] += watched
            for what in DEEDS:
                # An older version did not count everything yet.
                team[2][what] += watched if q[f"pemain_{what}_1"] or q[f"pemain_{what}_2"] else 0
                for name,number_,count in people(q[f"pemain_{what}_{i}"]):
                    p = next((p for p in found if p["tim"]==q[f"tim_{i}"] and any(one_player((n,p["nomor"]),(name,number_)) for n in p["nama"])),None)
                    if p is None:
                        p = dict(tim=q[f"tim_{i}"],nama=Counter(),nomor=number_,**dict.fromkeys(DEEDS,0))
                        found.append(p)
                    p["nomor"] = p["nomor"] or number_
                    p["nama"][name] += count
                    p[what] += count
    for p in found:
        p["laga"],p["menit"],counted_for = teams[p["tim"]]
        p["nama"] = p["nama"].most_common(1)[0][0]
        for what in DEEDS:
            p[what+"_per_90"] = round(90*p[what]/counted_for[what],1) if counted_for[what]>=45 else ""
    return sorted(found,key=lambda p:(-p["tembakan"],-p["dipotong"],-p["memotong"],p["tim"],p["nama"]))


def known_players(folder):
    """Team -> number and name of everybody seen for it in earlier matches."""
    teams = {}
    try:
        with (Path(folder)/PLAYERS).open(newline="",encoding="utf-8-sig") as file:
            for q in csv.DictReader(file):
                if q["nomor"].isdigit():
                    teams.setdefault(q["tim"],[]).append((int(q["nomor"]),q["nama"]))
    except (OSError,KeyError,ValueError,AttributeError):
        return {}
    return teams


def teams_told(seen,first,second):
    """Which of the two squads on the plates is the team named first, by who played for whom before; else None.

    seen: (squad, number, name). In 80 matches of December 2026 three players of
    other matches named 65 right and none wrong; the rest had too few names.
    """
    votes = [0,0]
    for squad,shirt,name in seen:
        plays = [any(one_player((name,shirt),(n,k)) for k,n in group) for group in (first,second)]
        if plays[0]!=plays[1]:
            votes[squad if plays[0] else 1-squad] += 1
    best = int(votes[1]>votes[0])
    return best if votes[best]>=3 and votes[best]>=4*votes[1-best] else None


def players_html(rows):
    if not rows:
        return "<p class='verdict'>Belum ada laga dengan catatan nama pemain.</p>"
    parts = []
    for what,title in (("tembakan","Paling sering menembak"),("dipotong","Operannya paling sering dipotong"),("memotong","Paling sering memotong operan"),("mematikan","Paling sering mematikan penyerang")):
        best = sorted((p for p in rows if p[what]),key=lambda p:(-p[what],-(p[what+"_per_90"] or 0)))[:MOST]
        body = "".join(f"<tr><td class='name'>{escape(p['nama'])}</td><td>{escape(p['tim'])}</td><td><b>{p[what]}</b></td>"
                       f"<td>{str(p[what+'_per_90']).replace('.',',') or '·'}</td><td>{p['laga']}{'*' if p['laga']<OFTEN else ''}</td></tr>" for p in best)
        parts.append(f"<h4>{title}</h4>"+(f"<div class='chart'><table><thead><tr><th class='name'>Pemain</th><th>Tim</th><th>Jumlah</th><th>Per 90 menit</th><th>Laga tim</th></tr></thead><tbody>{body}</tbody></table></div>"
                                          if body else "<p class='soft'>Belum ada.</p>"))
    return "".join(parts)+(f"<p class='soft'>Dihitung hanya selama laga ditonton dan namanya terbaca, jadi angkanya lebih kecil daripada sebenarnya. Laga tim = berapa laga tim itu yang tercatat, bukan berapa kali pemainnya turun. "
                           f"Tanda * berarti timnya baru tercatat kurang dari {OFTEN} laga, terlalu sedikit untuk menyebutnya kebiasaan. Semua pemain ada di {PLAYERS}.</p>")


def line(match):
    """The line of one match. What was not measured stays empty, never zero."""
    marked = counters(match["rows"])
    rows = [row for row,_ in marked]
    # Team a is the first or second name on the board; the shirts tell where a row does not say it.
    shirts = {row["warna_"+k]:row["tim_"+k] for row in rows for k in "ab" if row.get("tim_"+k) in match["names"]}
    def side(row,i):
        name = row["tim_a"] if row["tim_a"] in match["names"] else shirts.get(row["warna_a"])
        return None if name is None else "ab"[(name==match["names"][0])==bool(i)]
    # Before corners were counted, saves and shots wide were hardly ever seen.
    known = lambda name:COUNTS["pojok" if name in ("melenceng","kiper_tangkap","kiper_tepis") else name].format(k="a",r="b") in rows[-1]
    def count(part,name,i):
        def value(row):
            k = side(row,i)
            return int(number(row.get(COUNTS[name].format(k=k,r="b" if k=="a" else "a"))) or 0) if k else 0
        return total(part,value)
    both = lambda part,name:total(part,lambda row:sum(int(number(row.get(COUNTS[name].format(k=k,r=k))) or 0) for k in "ab"))
    clocks = match["clocks"]
    start,end = median(clocks[:3]),median(clocks[-3:])
    result = dict(tanggal=rows[0]["saat"].strftime("%d/%m/%Y"),mulai=rows[0]["waktu"],selesai=rows[-1]["waktu"],
                  tim_1=match["names"][0],tim_2=match["names"][1],skor_awal="%d-%d"%match["first"],skor_akhir="%d-%d"%match["last"],
                  total_gol=sum(match["last"]),menit_awal=int(clocks[0]),menit_akhir=int(clocks[-1]),
                  pantauan="terpotong" if end<88 else "penuh" if start<=10 else "sampai akhir",
                  terbuka=average(rows,"skor_keterbukaan_60s"),tempo=average(rows,"indeks_tempo"),
                  terbaca_pct=average(rows,"gerak_pct"),catatan=" ".join(match["logs"]))
    for name in COUNTS:
        for i in (0,1):
            result[f"{name}_{i+1}"] = count(marked,name,i) if known(name) and shirts else ""
    for what in DEEDS:
        for i in (0,1):
            def cell(row):
                k = side(row,i)
                return people(row.get(f"pemain_{what}_{k}")) if k else []
            everyone = {(name,n) for row,_ in marked for name,n,_ in cell(row)}
            sums = {who:total(marked,lambda row:sum(c for name,n,c in cell(row) if (name,n)==who)) for who in everyone}
            result[f"pemain_{what}_{i+1}"] = "; ".join(f"{name}{f' ({n})' if n else ''} {c}" for (name,n),c in
                                                       sorted(sums.items(),key=lambda e:(-e[1],e[0][0])) if c)
            if f"pemain_{what}_a" in rows[-1]:
                result[f"pemain_{what}_{i+1}"] = result[f"pemain_{what}_{i+1}"] or "-"      # counted, and there was nobody
    for name in SHOWN:          # what the game itself showed last, in the order of the names already
        last = next((row for row in reversed(rows) if row.get(f"resmi_{name}_1")),{})
        result.update({f"resmi_{name}_{part}":last.get(f"resmi_{name}_{part}","") for part in (1,2,"menit")})
    # What the first half of the part watched looked like, and the goals after it.
    middle = next((n for n,row in enumerate(rows) if (m:=minute(row["menit"])) is not None and m>=(start+end)/2),None)
    if end>=88 and end-start>=30 and middle and known("pojok"):
        early = marked[:middle]
        score = next((g for g in map(goals,reversed(rows[:middle])) if g),match["first"])
        for name in SIGNS:
            if name in COUNTS and any(COUNTS[name].format(k="a",r="b") not in row for row in rows[:middle]):
                continue        # an older version did not count it
            field = {"terbuka":"skor_keterbukaan_60s","tempo":"indeks_tempo"}.get(name)
            result[name+"_paruh_awal"] = average(rows[:middle],field) if field else both(early,name)
        result["gol_sesudahnya"] = sum(match["last"])-sum(score)
    return {field:result.get(field,"") for field in FIELDS}


def by_chance(high,low,rounds=2000):
    """How often a random split differs at least this much."""
    every,gap,dice = high+low,abs(mean(high)-mean(low)),random.Random(1)
    hits = 0
    for _ in range(rounds):
        dice.shuffle(every)
        hits += abs(mean(every[:len(high)])-mean(every[len(high):]))>=gap-1e-9
    return hits/rounds


def signs(lines):
    """Goals after a first part with much and with little of each sign: name, matches, much, little, chance."""
    found = []
    for name,title in SIGNS.items():
        pairs = [(float(q[name+"_paruh_awal"]),float(q["gol_sesudahnya"])) for q in lines
                 if q[name+"_paruh_awal"] not in ("",None) and q["gol_sesudahnya"] not in ("",None)]
        if len(pairs)<ENOUGH:
            continue
        limit = median(v for v,_ in pairs)
        high,low = [g for v,g in pairs if v>limit],[g for v,g in pairs if v<=limit]
        if min(len(high),len(low))>=5:
            found.append((title,len(pairs),mean(high),mean(low),by_chance(high,low)))
    return found


def page(lines):
    cell = lambda q,name:f"{q[name+'_1']} - {q[name+'_2']}" if q[name+"_1"]!="" else "·"
    said = lambda q:"<br>".join(escape(spoken(name,*(q[f"resmi_{name}_{part}"] for part in (1,2,"menit"))))
                                for name in SHOWN if q[f"resmi_{name}_1"]!="") or "·"
    saves = lambda q:" - ".join(str(int(q[f"kiper_tangkap_{i}"])+int(q[f"kiper_tepis_{i}"])) for i in (1,2)) if q["kiper_tepis_1"]!="" else "·"
    body = "".join(
        f"<tr><td>{escape(q['tanggal'][:5])} {escape(q['mulai'][:5])}</td><td class='name'>{escape(q['tim_1'])} - {escape(q['tim_2'])}</td><td><b>{escape(q['skor_akhir'])}</b></td>"
        f"<td>{q['menit_awal']} - {q['menit_akhir']}{'*' if q['pantauan']=='terpotong' else ''}</td><td>{cell(q,'tembakan')}</td><td>{cell(q,'tepat')}</td><td>{cell(q,'dekat')}</td>"
        f"<td>{saves(q)}</td><td>{cell(q,'pojok')}</td><td>{cell(q,'potong_operan')}</td><td>{q['terbuka'] if q['terbuka']!='' else '·'}</td><td class='name'>{said(q)}</td></tr>" for q in reversed(lines))
    done = [q for q in lines if q["pantauan"]!="terpotong"]
    usable = sum(q["gol_sesudahnya"]!="" for q in lines)
    head = f"{len(lines)} laga tercatat, {len(done)} di antaranya ditonton sampai akhir"
    if done:
        head += f", rata-rata {mean(int(q['total_gol']) for q in done):.1f} gol per laga".replace(".",",")
    found = signs(lines)
    if usable<ENOUGH or not found:
        verdict = f"Belum bisa disimpulkan: baru {min(usable,ENOUGH)} dari {ENOUGH} laga yang cukup lengkap."
        table = ""
    else:
        clear = [title.lower() for title,_,high,low,chance in found if chance<.01 and high>low]
        verdict = ("Yang diikuti lebih banyak gol: "+", ".join(clear)+"." if clear else
                   "Belum ada tanda yang benar-benar diikuti lebih banyak gol.")
        table = ("<div class='chart'><table><thead><tr><th>Tanda di paruh awal</th><th>Laga</th><th>Gol sesudahnya kalau banyak</th><th>Kalau sedikit</th><th>Kemungkinan kebetulan</th></tr></thead><tbody>"
                 +"".join(f"<tr><th>{title}</th><td>{n}</td><td>{high:.1f}</td><td>{low:.1f}</td><td>{chance:.0%}</td></tr>".replace(".",",") for title,n,high,low,chance in found)
                 +"</tbody></table></div>")
    return (f'<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Rekap laga</title><style>{STYLE}main{{max-width:980px}}td{{white-space:nowrap}}.name{{text-align:left}}</style></head><body><main><h1>Rekap laga</h1>"
            f"<p class='verdict'>{head}.</p><div class='chart'><table><thead><tr><th>Waktu</th><th class='name'>Laga</th><th>Skor</th><th>Menit ditonton</th><th>Tembakan</th><th>Tepat</th>"
            f"<th>Dari dekat</th><th>Penyelamatan</th><th>Pojok</th><th>Interception</th><th>Terbuka</th><th class='name'>Angka resmi gim</th></tr></thead><tbody>{body}</tbody></table></div>"
            "<p class='soft'>Angka kiri untuk tim pertama, kanan untuk tim kedua, dihitung hanya selama laga ditonton. Tanda * berarti laga tidak ditonton sampai akhir, jadi skornya belum tentu skor akhir. Titik berarti tidak terukur. Angka resmi gim dibaca dari panel statistik yang sesekali muncul di video dan berlaku sampai menit itu.</p>"
            f"<h3>Pemain, dari semua laga</h3>{players_html(players(lines))}"
            f"<h3>Tanda mana yang diikuti banyak gol?</h3><p class='verdict'>{verdict}</p>{table}"
            "<p class='soft'>Setiap laga dibagi dua: tanda dihitung di paruh awal yang ditonton, gol dihitung sesudahnya. Hanya laga yang ditonton paling sedikit 30 menit permainan dan sampai akhir yang dipakai. Ini gambaran dari laga yang sudah lewat, bukan ramalan.</p>"
            "</main></body></html>")


def save(path,text):
    """Replace the file in one go, so that it is never half written."""
    fresh = path.with_name(path.name+".baru")
    fresh.write_text(text,encoding="utf-8-sig" if path.suffix==".csv" else "utf-8",newline="")
    os.replace(fresh,path)


def update(folder,everything=False):
    """Add the matches of new logs; lines whose log is gone are kept. Returns all lines."""
    folder = Path(folder)
    table,old = folder/TABLE,[]
    logs = sorted(folder.glob("*_15s.csv"))
    if table.is_file():
        with table.open(newline="",encoding="utf-8-sig") as file:
            old = [{field:row.get(field) or "" for field in FIELDS} for row in csv.DictReader(file)]
        if not everything:
            since = table.stat().st_mtime-12*3600
            logs = [log for log in logs if log.stat().st_mtime>=since]
    names = {log.name for log in logs}
    # A match may have begun in an older log.
    names |= {name for q in old if names&set(q["catatan"].split()) for name in q["catatan"].split() if (folder/name).is_file()}
    logs = [folder/name for name in sorted(names)]
    lines = [q for q in old if not names&set(q["catatan"].split())]+[line(m) for m in matches(logs)]
    if not lines:
        return lines
    lines.sort(key=lambda q:(q["tanggal"][6:],q["tanggal"][3:5],q["tanggal"][:2],q["mulai"]))
    (folder/PAGE).write_text(page(lines),encoding="utf-8")
    buffer = io.StringIO()
    csv.writer(buffer).writerows([FIELDS,*([q[f] for f in FIELDS] for q in lines)])
    save(table,buffer.getvalue())
    rows = players(lines)
    if rows:
        buffer = io.StringIO()
        fields = ["tim","nama","nomor","laga","menit",*(f for what in DEEDS for f in (what,what+"_per_90"))]
        csv.writer(buffer).writerows([fields,*(["" if p[f] is None else p[f] for f in fields] for p in rows)])
        save(folder/PLAYERS,buffer.getvalue())
    return lines


def main():
    lines = update(FOLDER,True)
    print(f"Rekap: {len(lines)} laga di {FOLDER/PAGE}")
    if hasattr(os,"startfile"):
        os.startfile(FOLDER/PAGE)


if __name__ == "__main__":
    main()
