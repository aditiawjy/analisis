"""Four signs fixed on 31 December 2026, tested on the matches watched after that.

They were found in the older logs, so those cannot prove them: only logs with the
columns made for this test count. Do not change the signs while the test runs.
"""
import csv
import re
from pathlib import Path

from goal_chance import minute_of, number

SIGNS = {"A":"satu pemain 3+ tembakan tepat","B":"satu pemain lawan 3+ kali salah","C":"A dan B bersamaan","D":"tim itu 6+ tembakan"}
WINDOW = 15       # match minutes in which the goal has to fall
LATE = 3          # reports of 15 seconds; a goal on the board this soon may be the very shot that made the sign
LAST = 80         # signs after this minute leave too little time to be judged
FULL = 90
NEAR = 5          # match minutes between a sign and the ordinary moment it is compared with
FEW,GOOD = 30,100
ENOUGH = 20       # signs before one of them is called better or worse than usual
OTHERS = 3        # ordinary moments that make a comparison
FIELDS = "catatan","laga","menit","skor","tim","tanda","pemain","pemain_lawan","jadi_gol","pembanding_pct"


def times(text):
    """RONALDO (7) 4 -> 4"""
    found = re.search(r"(\d+)$",text or "")
    return int(found.group(1)) if found else 0


def holds(row,k):
    """Which of the signs team k shows in this report."""
    a = times(row["tepat_terbanyak_"+k])>=3
    b = times(row["salah_terbanyak_"+"ba"["ab".index(k)]])>=3
    return {"A":a,"B":b,"C":a and b,"D":(number(row.get(f"tembakan_{k}_laga")) or 0)>=6}


def moments(rows):
    """The reports of one log that know teams, score and minute, per match."""
    matches = {}
    for row in rows:
        score,names = row.get("skor") or "",(row.get("nama_1"),row.get("nama_2"))
        if not re.fullmatch(r"\d+-\d+",score) or not all(names) or names[0]==names[1]:
            continue
        found = matches.setdefault(row.get("laga"),[])
        minute = minute_of(row.get("menit"))
        if minute is None or found and minute<found[-1]["minute"]:
            minute = found[-1]["minute"] if found else None         # no clock during a replay
        if minute is None:
            continue
        # The columns a and b are in the order of the colours, the score in that of the names.
        sides = "ab" if row.get("tim_a")==names[0] else "ba" if row.get("tim_a")==names[1] else None
        found.append(dict(minute=minute,score=tuple(map(int,score.split("-"))),names=names,row=row,
                          sides=sides if row.get("pemetaan_tim") else None))
    return [m for m in matches.values() if m]


def matches_in(folder):
    """Every match seen with this version; one that was opened again goes on where it was."""
    found = []
    for path in sorted(Path(folder).glob("*_15s.csv")):
        with path.open(newline="",encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        # The shots were counted a little differently before these columns came, on the evening of 31 December 2026.
        if not rows or not {"tepat_terbanyak_a","pemain_naik_15m_a"}<=set(rows[0]):
            continue
        for match in moments(rows):
            for m in match:
                m["log"] = path.name
            last = found[-1][-1] if found else None
            if (last and last["names"]==match[0]["names"] and match[0]["minute"]>=last["minute"]
                    and all(x>=y for x,y in zip(match[0]["score"],last["score"]))):
                found[-1] += match
            else:
                found.append(match)
    return found


def scored(match,i,side):
    """Whether that side (0 or 1) scored within the window after report i, None when it was not all seen.

    A goal in a window that broke off does not count either: without one nobody would know, so only the goals would remain.
    """
    end = match[i]["minute"]+WINDOW
    later = match[i+LATE:]
    if match[i]["minute"]>LAST or not later or later[0]["minute"]>end or match[-1]["minute"]<min(end,FULL)-.5:
        return None
    before = later[0]["score"][side]
    for n,m in enumerate(later):
        if m["minute"]>end:
            return False
        # Read once only, it was a misreading.
        if m["score"][side]>before and all(x["score"][side]>before for x in later[n+1:n+2]):
            return True
    return False


def lead(m,side):
    return max(-1,min(1,m["score"][side]-m["score"][1-side]))


def collect(matches):
    """The first time each team showed each sign, beside ordinary moments of a like minute and score."""
    states = []         # per match and side: (report number, its signs)
    for match in matches:
        for side in (0,1):
            states.append((match,side,[(i,holds(m["row"],m["sides"][side])) for i,m in enumerate(match) if m["sides"]]))
    judged = {}
    def outcome(match,i,side):
        key = id(match),i,side
        if key not in judged:
            judged[key] = scored(match,i,side)
        return judged[key]
    found = []
    for match,side,seen in states:
        for sign in SIGNS:
            i = next((i for i,held in seen if held[sign]),None)
            if i is None:
                continue
            m = match[i]
            ordinary = []
            for other,s,those in states:
                if other is match and s==side:
                    continue
                near = sorted((abs(other[j]["minute"]-m["minute"]),j) for j,held in those
                              if not held[sign] and lead(other[j],s)==lead(m,side) and abs(other[j]["minute"]-m["minute"])<=NEAR)
                hit = next((h for h in (outcome(other,j,s) for _,j in near) if h is not None),None)
                if hit is not None:
                    ordinary.append(hit)
            k = m["sides"][side]
            hit = outcome(match,i,side)
            found.append(dict(catatan=m["log"],laga=m["row"].get("laga"),menit=int(m["minute"]),skor="-".join(map(str,m["score"])),tim=m["names"][side],
                              tanda=sign,pemain=m["row"]["tepat_terbanyak_"+k],pemain_lawan=m["row"]["salah_terbanyak_"+"ba"["ab".index(k)]],
                              jadi_gol={True:"ya",False:"tidak",None:"tidak diketahui"}[hit],
                              pembanding_pct=round(100*sum(ordinary)/len(ordinary)) if len(ordinary)>=OTHERS else ""))
    return found


def goals_in(matches):
    return sum(max(0,x-y) for match in matches for x,y in zip(match[-1]["score"],match[0]["score"]))


def report(found,matches,between):
    goals = goals_in(matches)
    lines = ["",f"Uji empat tanda: seberapa sering tim itu mencetak gol dalam {WINDOW} menit laga"]
    if not matches:
        return "\n".join(lines+["Belum ada data. Terisi setelah laga dipantau dengan versi ini."])
    lines += [f"Sudah {len(matches)} laga dan {goals} gol baru.",f"{'Tanda':<36}{'jadi gol':<20}{'kira-kira':<14}keadaan biasa"]
    for sign,name in SIGNS.items():
        rows = [r for r in found if r["tanda"]==sign and r["jadi_gol"] in ("ya","tidak")]
        # Both shares have to come from the same signs.
        rows = [r for r in rows if r["pembanding_pct"]!=""] or rows
        label = f"{sign}  {name}"
        if not rows:
            lines.append(f"{label:<36}-")
            continue
        hits = sum(r["jadi_gol"]=="ya" for r in rows)
        low,high = between(hits,len(rows))
        usual = [r["pembanding_pct"] for r in rows if r["pembanding_pct"]!=""]
        usual = sum(usual)/len(usual) if usual else None
        verdict = ""
        if goals>=FEW and len(rows)>=ENOUGH and usual is not None:
            verdict = "  lebih sering" if low>usual else "  lebih jarang" if high<usual else "  belum ada beda jelas"
        share = f"{100*hits/len(rows):.0f}% ({hits} dari {len(rows)})"
        lines.append(f"{label:<36}{share:<20}{f'{low:.0f}-{high:.0f}%':<14}{'-' if usual is None else f'{usual:.0f}%'}{verdict}")
    unknown = sum(r["jadi_gol"]=="tidak diketahui" for r in found)
    if unknown:
        lines.append(f"Tidak dihitung karena {WINDOW} menit sesudahnya tidak terlihat semua, atau baru muncul setelah menit {LAST}: {unknown} tanda")
    if goals<FEW:
        lines.append(f"Belum bisa disimpulkan. Perlu paling sedikit {FEW} gol baru, sebaiknya {GOOD}.")
    elif goals<GOOD:
        lines.append(f"Baru gambaran awal. Lebih bisa dipercaya mulai {GOOD} gol.")
    return "\n".join(lines)


def save(found,path):
    with Path(path).open("w",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(found)
