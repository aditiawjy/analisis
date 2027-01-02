"""Test the goal sign against the goals that really happened in the logs.

python cek_peluang.py            all logs in the rekaman folder
"""
import argparse
import csv
from pathlib import Path
from statistics import median

import uji_tanda
from goal_chance import another_goal, minute_of, number, stalled

FOLDER = Path(__file__).resolve().parent/"rekaman"
LEVELS = ("RENDAH","SEDANG","TINGGI")
SOON = 10,70      # the goal has to follow this many seconds after the sign
FEW,GOOD = 30,100
HELD = 2          # seconds somebody was seen on the ball, or the shares mean nothing


def seconds(clock):
    h,m,s = map(int,clock.split()[-1].split(":"))
    return 3600*h+60*m+s


def after(start,end):
    """Seconds from start to end, also across midnight."""
    return (seconds(end)-seconds(start)+43200)%86400-43200


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def collect(folder):
    """Every 15 s report with a sign, and whether a goal soon followed."""
    signs,goals,logs = [],[],0
    for path in sorted(Path(folder).glob("*_15s.csv")):
        rows = read(path)
        if not rows or "peluang_a" not in rows[0]:
            continue
        logs += 1
        other = path.with_name(path.name.replace("_15s.csv","_gol.csv"))
        found = read(other) if other.is_file() else []
        goals += found
        for row in rows:
            if row["pola"]=="JEDA" or not row["peluang_a"] or not row["peluang_b"]:
                continue
            near = [g for g in found if g["laga"]==row["laga"]
                    and SOON[0]<=after(row["waktu"],g["waktu"])-float(g["detik_sebelum_papan"])<=SOON[1]]
            best = max(LEVELS.index(row["peluang_a"]),LEVELS.index(row["peluang_b"]))
            signs.append((LEVELS[best],bool(near)))
    return signs,goals,logs


def team_rows(folder,column):
    """Every report that knows its teams and has this column, with the goals that soon followed."""
    for path in sorted(Path(folder).glob("*_15s.csv")):
        rows = read(path)
        if not rows or column not in rows[0]:
            continue
        other = path.with_name(path.name.replace("_15s.csv","_gol.csv"))
        found = read(other) if other.is_file() else []
        for row in rows:
            if row["pola"]=="JEDA" or not row.get("pemetaan_tim"):
                continue
            near = [g for g in found if g["laga"]==row["laga"]
                    and SOON[0]<=after(row["waktu"],g["waktu"])-float(g["detik_sebelum_papan"])<=SOON[1]]
            # Otherwise nobody knows whose goal it was.
            if all(g["tim"] for g in near):
                yield row,near


def by_team(folder):
    """Every sign of one team, and whether that same team soon scored."""
    signs = []
    for row,near in team_rows(folder,"peluang_a"):
        scorers = {g["warna_"+g["tim"]] for g in near}
        signs += [(row["peluang_"+k],row["warna_"+k] in scorers) for k in "ab" if row["peluang_"+k]]
    return signs


def by_possession(folder):
    """Each team's share of the time somebody was seen on the ball, and whether it soon scored."""
    signs = []
    for row,near in team_rows(folder,"pegang_bola_a"):
        held = [float(row["pegang_bola_"+k] or 0) for k in "ab"]
        if sum(held)<HELD:
            continue
        scorers = {g["warna_"+g["tim"]] for g in near}
        signs += [(seconds/sum(held),row["warna_"+k] in scorers) for k,seconds in zip("ab",held)]
    return signs


def possession_report(signs):
    lines = ["","Pegang bola: seberapa sering tim itu mencetak gol dalam 1 menit"]
    if not signs:
        return "\n".join(lines+["Belum ada data. Terisi setelah laga direkam dengan versi ini."])
    for name,low,high in (("lebih banyak",.5,2),("lebih sedikit",-1,.5)):
        hits = [hit for share,hit in signs if low<share<high]
        lines.append(f"{name:<16}"+(f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)} laporan)" if hits else "-"))
    return "\n".join(lines)


def by_weakness(folder):
    """The weak spots a team showed in each report, and whether it soon conceded."""
    signs = []
    for row,near in team_rows(folder,"titik_lemah_a"):
        losers = {g["warna_"+"ba"["ab".index(g["tim"])]] for g in near}
        signs += [(row["titik_lemah_"+k],row["warna_"+k] in losers) for k in "ab" if row["titik_lemah_"+k]]
    return signs


def weakness_report(signs):
    lines = ["","Titik lemah: seberapa sering tim itu kebobolan dalam 1 menit"]
    if not signs:
        return "\n".join(lines+["Belum ada data. Terisi setelah aplikasi mencatat titik lemah."])
    for name in ("tidak ada","ruang kosong","kiper","bek","bek ketinggalan"):
        hits = [hit for text,hit in signs if name in text.split(" + ")]
        lines.append(f"{name:<16}"+(f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)} laporan)" if hits else "-"))
    return "\n".join(lines)


def by_signal(folder):
    """Every signal in the logs, and the goals of known teams in the matches with such a log."""
    rows,goals = [],0
    for path in sorted(Path(folder).glob("*_sinyal.csv")):
        rows += [dict(row,catatan=path.name) for row in read(path)]
        other = path.with_name(path.name.replace("_sinyal.csv","_gol.csv"))
        goals += sum(bool(g["tim"]) for g in read(other)) if other.is_file() else 0
    return rows,goals


def between(hits,n):
    """The range in which the real share lies in 9 of 10 cases (Wilson)."""
    z,p = 1.645,hits/n
    middle,width = p+z*z/(2*n),z*(p*(1-p)/n+z*z/(4*n*n))**.5
    return 100*(middle-width)/(1+z*z/n),100*(middle+width)/(1+z*z/n)


def signal_report(rows,goals):
    lines = ["","Sinyal: seberapa sering tim itu mencetak gol dalam 12 detik"]
    if not rows:
        return "\n".join(lines+["Belum ada data. Terisi setelah laga dipantau dengan versi ini."])
    known = [r for r in rows if r["jadi_gol"] in ("ya","tidak")]
    tests = [(name,lambda r,name=name:r["sinyal"]==name) for name in ("kalah lari","bek ketinggalan","ruang kosong")]
    tests.append(("lari/ketinggalan + teman ikut",lambda r:r["sinyal"]!="ruang kosong" and int(r["teman_ikut"] or 0)>0))
    for name,test in tests:
        hits = [r["jadi_gol"]=="ya" for r in known if test(r)]
        lines.append(f"{name:<30}"+("-" if not hits else f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)} sinyal), "
                                    "kira-kira antara {:.0f}% dan {:.0f}%".format(*between(sum(hits),len(hits)))))
    seen = {(r["catatan"],r["laga"],r["skor_gol"]) for r in known if r["jadi_gol"]=="ya"}
    lines.append(f"Gol yang didahului sinyal: {len(seen)} dari {goals}")
    if len(known)<len(rows):
        lines.append(f"Tidak dihitung karena hasilnya tidak diketahui: {len(rows)-len(known)} sinyal")
    if goals<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} gol, sebaiknya {GOOD}.")
    return "\n".join(lines)


DEFENCE = {"garis_bek_3d":"garis bek 3 detik sebelumnya (m)","garis_bek":"garis bek saat tembakan (m)",
           "bek_depan":"bek di depan bola","bek_kotak":"bek di kotak","ruang":"jarak bek ke penembak (m)","lari_bek":"lari bek (m/detik)"}


def by_shot(folder):
    return [row for path in sorted(Path(folder).glob("*_tembakan.csv")) for row in read(path)]


def shot_report(rows):
    """What the defenders did before goals, beside the shots that were no goal."""
    lines = ["","Bek sebelum tembakan (nilai tengah)      gol      bukan gol"]
    goals = sum(r["jadi_gol"]=="ya" for r in rows)
    if not any(r["jadi_gol"] in ("ya","tidak") for r in rows):
        return "\n".join(lines[:1]+["Bek sebelum tembakan","Belum ada data. Terisi setelah laga dipantau dengan versi ini."])
    for key,name in DEFENCE.items():
        text = ""
        for outcome in ("ya","tidak"):
            values = [float(r[key]) for r in rows if r["jadi_gol"]==outcome and r.get(key)]
            text += f"{f'{median(values):.1f} ({len(values)})' if values else '-':>12}"
        lines.append(f"{name:<36}{text}")
    if goals<FEW:
        lines.append(f"Belum bisa disimpulkan, baru {goals} gol. Perlu paling sedikit {FEW}, sebaiknya {GOOD}.")
    return "\n".join(lines)


def by_stall(folder):
    """Every report that can be judged: whether play was going nowhere, and whether a goal soon followed."""
    found = []
    for path in sorted(Path(folder).glob("*_15s.csv")):
        rows,other = read(path),path.with_name(path.name.replace("_15s.csv","_gol.csv"))
        goals = read(other) if other.is_file() else []
        for i,row in enumerate(rows):
            why = stalled(rows[max(0,i-3):i+1][::-1])
            if row["pola"]=="JEDA" or why is None or after(row["waktu"],rows[-1]["waktu"])<SOON[0]:
                continue
            found.append((why,any(g["laga"]==row["laga"] and SOON[0]<=after(row["waktu"],g["waktu"])-float(g["detik_sebelum_papan"])<=SOON[1]
                                  for g in goals)))
    return found


def stall_report(found):
    lines = ["","Permainan mandek: diikuti gol dalam 1 menit"]
    for name,test in (("mandek",bool),("  temponya lambat",lambda w:"lambat" in w),("  bola lama di tengah",lambda w:"tengah" in w),
                      ("tidak mandek",lambda w:not w)):
        hits = [hit for why,hit in found if test(why)]
        lines.append(f"{name:<24}"+(f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)} laporan)" if hits else "-"))
    return "\n".join(lines)


def by_minute(folder):
    """Per minute asked the matches seen from there to the end, and whether another goal fell."""
    asked = {m:[] for m in (45,60,70,80)}
    for path in sorted(Path(folder).glob("*_15s.csv")):
        matches = {}
        for row in read(path):
            minute,score = minute_of(row.get("menit")),row.get("skor") or ""
            if minute is not None and score.replace("-","").isdigit() and row.get("nama_1") and row.get("nama_2"):
                matches.setdefault(row.get("laga"),[]).append((minute,sum(map(int,score.split("-")))))
        for rows in matches.values():
            run = rows[:1]
            for minute,goals in rows[1:]:       # a clock or score read wrong never goes back
                if minute>=run[-1][0]-.5 and 0<=goals-run[-1][1]<=2:
                    run.append((minute,goals))
            if run[-1][0]>=88:
                for m,found in asked.items():
                    before = [goals for minute,goals in run if minute<=m]
                    if before:
                        found.append(run[-1][1]>before[-1])
    return asked


def chance_report(asked):
    lines = ["","Prediksi akan ada gol lagi     perkiraan   kenyataan"]
    for minute,found in asked.items():
        lines.append(f"mulai menit {minute:<18}{another_goal(minute):>7}%   "+
                     (f"{100*sum(found)/len(found):>6.0f}% ({sum(found)} dari {len(found)} laga)" if found else "     -"))
    return "\n".join(lines)


LATE_START,LATE_GAP,LATE_END = (60,75),2,15     # match minutes: two windows a match; a goal sooner was already on its way


def by_late(folder,signs=lambda row:number(row.get("tanda_menit_60"))):
    """Per window after minute 60 the signs at its start, and whether a goal fell 2-15 match minutes later."""
    found = []
    for path in sorted(Path(folder).glob("*_15s.csv")):
        matches = {}
        for row in read(path):
            minute,score = minute_of(row.get("menit")),row.get("skor") or ""
            if minute is not None and score.replace("-","").isdigit() and row.get("nama_1") and row.get("nama_2"):
                matches.setdefault(row.get("laga"),[]).append((minute,sum(map(int,score.split("-"))),row))
        for rows in matches.values():
            run = rows[:1]
            for minute,goals,row in rows[1:]:       # a clock or score read wrong never goes back
                if minute>=run[-1][0]-.5 and 0<=goals-run[-1][1]<=2:
                    run.append((minute,goals,row))
            for start in LATE_START:
                first = next((r for r in run if start<=r[0]<=start+3),None)
                count = first and signs(first[2])
                if count is None or run[-1][0]<min(first[0]+LATE_END,90):
                    continue
                window = [r for r in run if first[0]+LATE_GAP<=r[0]<=first[0]+LATE_END]
                before = [r for r in run if r[0]<first[0]+LATE_GAP]
                found.append((count,bool(window) and window[-1][1]>before[-1][1]))
    return found


def late_report(found):
    lines = ["","Tanda menit 60 ke atas: gol 2-15 menit laga sesudahnya"]
    for name,test in (("3 tanda atau lebih",lambda n:n>=3),("kurang dari 3",lambda n:n<3)):
        hits = [hit for n,hit in found if test(n)]
        lines.append(f"{name:<24}"+("-" if not hits else f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)}), "
                                    "kira-kira antara {:.0f}% dan {:.0f}%".format(*between(sum(hits),len(hits)))))
    if sum(n>=3 for n,_ in found)<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} kali dengan 3 tanda.")
    return "\n".join(lines)


def named_numbers(text):
    """{"H. KANE (9)": 14} of "H. KANE (9) 14; GREALISH (11) 12"."""
    return {name:int(n) for part in (text or "").split("; ") if " " in part for name,n in [part.rsplit(" ",1)] if n.isdigit()}


def by_scorer(folder):
    """Per goal of a known player: his place by sinyal_gol in his team 30 to 90 seconds before, and how many had one; None when not listed."""
    found = []
    for path in sorted(Path(folder).glob("*_15s.csv")):
        rows = read(path)
        if not rows or "sinyal_gol_a" not in rows[0]:
            continue
        for i,(old,row) in enumerate(zip(rows,rows[1:]),1):
            for k in "ab":
                if any(old[key]!=row[key] for key in ("laga","tim_"+k)):
                    continue
                before,now = named_numbers(old["pemain_gol_"+k]),named_numbers(row["pemain_gol_"+k])
                known = [named_numbers(r["sinyal_gol_"+k]) for r in rows[max(0,i-6):max(0,i-1)][::-1] if (r["laga"],r["tim_"+k])==(row["laga"],row["tim_"+k])]
                known = next(filter(None,known),None)
                if known:
                    found += [(1+sum(v>known[name] for v in known.values()) if name in known else None,len(known))
                              for name,n in now.items() if n>before.get(name,0)]
    return found


def scorer_report(found):
    lines = ["","Sinyal gol pemain: pencetak ada di 3 teratas timnya sebelum gol"]
    if not found:
        return "\n".join(lines+["Belum ada data. Terisi setelah laga dipantau dengan versi ini."])
    guess = sum(min(1,3/n) for _,n in found)
    lines.append(f"{sum(place is not None and place<=3 for place,_ in found)} dari {len(found)} gol, asal tebak kira-kira {guess:.0f}")
    if len(found)<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} gol.")
    return "\n".join(lines)


OPENINGS = {"awal babak 1":(0,15),"awal babak 2":(45,60)}
BUSY = 4          # shots of both teams in such a quarter of an hour; about half of the matches have as many


def by_opening(folder):
    """Matches seen through the opening of a half: its shots, the goals after it and the minutes seen after it."""
    found = {name:[] for name in OPENINGS}
    for path in sorted(Path(folder).glob("*_15s.csv")):
        matches = {}
        for row in read(path):
            minute,score = minute_of(row.get("menit")),row.get("skor") or ""
            shots = [number(row.get(f"tembakan_{k}_laga")) for k in "ab"]
            if minute is not None and score.replace("-","").isdigit() and None not in shots:
                matches.setdefault(row.get("laga"),[]).append((minute,sum(map(int,score.split("-"))),sum(shots)))
        for rows in matches.values():
            for name,(start,end) in OPENINGS.items():
                part,later = [r for r in rows if start<=r[0]<=end],[r for r in rows if r[0]>end]
                if part and later and part[0][0]<=start+4 and part[-1][0]>=end-3 and later[-1][0]>=end+10:
                    found[name].append((part[-1][2]-part[0][2],max(0,later[-1][1]-part[-1][1]),later[-1][0]-end))
    return found


def opening_report(found):
    lines = ["","Awal babak: apakah awal yang ramai diikuti gol sesudahnya?"]
    for name,matches in found.items():
        for title,test in ((f"ramai ({BUSY}+ tembakan)",lambda n:n>=BUSY),("sepi",lambda n:n<BUSY)):
            group = [m for m in matches if test(m[0])]
            lines.append(f"{name}, {title:<21}"+("-" if not group else
                         f"ada gol di {sum(g>0 for _,g,_ in group)} dari {len(group)} laga ({sum(g for _,g,_ in group)} gol dalam {sum(m for *_,m in group):.0f} menit)"))
    if min(map(len,found.values()))<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} laga yang dipantau dari awal babak itu.")
    return "\n".join(lines)


def team_report(signs):
    lines = ["","Khusus gol oleh tim yang ditandai (hanya laga yang timnya dikenali)"]
    if not signs:
        return "\n".join(lines+["Belum ada data."])
    for name in LEVELS:
        hits = [hit for level,hit in signs if level==name]
        lines.append(f"{name:<12} "+(f"{100*sum(hits)/len(hits):.0f}% ({sum(hits)} dari {len(hits)} tanda)" if hits else "-"))
    return "\n".join(lines)


def report(signs,goals,logs):
    lines = [f"Catatan yang punya tanda peluang: {logs}",f"Gol yang tercatat: {len(goals)}"]
    if not signs:
        return "\n".join(lines+["","Belum ada data. Jalankan monitor dulu (tanpa --tanpa-log)."])
    lines += ["","Tanda        Lama tampil   Diikuti gol dalam 1 menit"]
    shares = {}
    for name in LEVELS:
        hits = [hit for level,hit in signs if level==name]
        share = 100*sum(hits)/len(hits) if hits else None
        shares[name] = share
        lines.append(f"{name:<12} {len(hits)/4:>6.0f} menit   "+("-" if share is None else f"{share:.0f}% ({sum(hits)} dari {len(hits)} laporan)"))
    total = 100*sum(hit for _,hit in signs)/len(signs)
    lines += [f"{'Rata-rata':<12} {len(signs)/4:>6.0f} menit   {total:.0f}%",""]
    if len(goals)<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} gol, sebaiknya {GOOD}.")
    else:
        high,low = shares["TINGGI"],shares["RENDAH"]
        if high is None or low is None:
            lines.append("Belum bisa disimpulkan. Salah satu tanda belum pernah muncul.")
        elif high>=2*low and high>=1.5*total:
            lines.append("Tanda TINGGI memang lebih sering diikuti gol.")
        elif high<=1.2*total:
            lines.append("Tanda TINGGI tidak lebih sering diikuti gol. Jangan dipakai sebagai pegangan.")
        else:
            lines.append("Tanda TINGGI sedikit lebih sering diikuti gol, tetapi bedanya kecil.")
        if len(goals)<GOOD:
            lines.append(f"Hasil ini masih kasar karena baru {len(goals)} gol.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Periksa apakah tanda peluang gol memang diikuti gol.")
    parser.add_argument("folder",nargs="?",default=FOLDER)
    folder = parser.parse_args().folder
    print(report(*collect(folder)))
    print(team_report(by_team(folder)))
    print(weakness_report(by_weakness(folder)))
    print(possession_report(by_possession(folder)))
    print(signal_report(*by_signal(folder)))
    print(shot_report(by_shot(folder)))
    print(chance_report(by_minute(folder)))
    print(stall_report(by_stall(folder)))
    print(opening_report(by_opening(folder)))
    print(late_report(by_late(folder)))
    print(scorer_report(by_scorer(folder)))
    matches = uji_tanda.matches_in(folder)
    signs = uji_tanda.collect(matches)
    print(uji_tanda.report(signs,matches,between))
    if signs:
        uji_tanda.save(signs,Path(folder)/"uji_tanda.csv")
        print(f"Daftar tiap tanda: {Path(folder)/'uji_tanda.csv'}")


if __name__ == "__main__":
    main()
