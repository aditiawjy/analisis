"""How well each team attacks and in which way: a verdict, the side it uses, the speed.

Like the verdict on the defence it describes what was seen so far. In 60 logged
teams no single figure told who would shoot or score later in the same match.
"""
from defense_grade import CROWDED, CLOSED, KEEP, LATE, MINIMUM, OFTEN, enough, goalless, heavy, on_board


LANES = "kiri","tengah","kanan"     # as the attacking team itself sees it
THIRD = 68/3        # metres; the pitch divided lengthwise in three
SEEN = 4            # attacks with a known side before a side is named
USUAL = .55         # share of them through one side; a third is what chance gives
QUICK,SLOW = 5.5,8.5  # seconds from midfield to the box; a quarter is quicker and a quarter slower
TIMED = 3           # attacks timed from midfield to the box before their speed is named


def lane(attack):
    """0, 1 or 2 for left, middle or right, or None when the ball was never placed."""
    y = attack.across
    return None if y is None else min(2,max(0,int(y/THIRD)))


def lane_stats(done,end):
    """Per attacking team the sides of all its attacks, and of those that reached the box."""
    result = {}
    for key in "ab":
        real = [a for t,k,kind,a in done if k==key and kind=="serangan" and t<=end]
        for name,attacks in (("lewat",real),("tembus",[a for a in real if a.result=="masuk"])):
            sides = [lane(a) for a in attacks]
            result.update({f"{name}_{word}_{key}":sides.count(i) for i,word in enumerate(LANES)})
    return result


def usual(stats,name,key,least=SEEN):
    """The side most attacks go through, or nothing while there is no clear one."""
    counts = [int(stats.get(f"{name}_{word}_{key}") or 0) for word in LANES]
    best = max(counts)
    return LANES[counts.index(best)] if sum(counts)>=least and best>=USUAL*sum(counts) else ""


def attack_grade(tried,entered,shots,aimed=0,goals=0,before="",board=None,minute=None):
    """TAJAM, BIASA, TUMPUL or "", and the reasons in words. The last three as for the defence."""
    reasons,seen = [],goals
    if board is not None:
        goals,seen = board,min(goals,board)
    if goals:
        reasons.append(f"{goals} gol")
    if tried:
        reasons.append(f"{entered} dari {tried} serangan masuk kotak")
    if shots:
        reasons.append(f"{shots} tembakan"+(f", {aimed} tepat" if aimed else ""))
    if not enough(tried,shots,goals):
        return "",reasons
    ease = KEEP if before=="TAJAM" else 1
    signs = (tried>=MINIMUM and entered>=OFTEN*ease*tried,shots>=2 and shots>=CROWDED*ease*tried,
             aimed>=2 and aimed>=.25*ease*tried,goals>=1)
    late = LATE/KEEP if before=="TAJAM" else LATE
    if heavy(seen,ease*tried,board,minute,late) or sum(signs)>=2 and not goalless(board,minute,late):
        return "TAJAM",reasons
    ease = 1/KEEP if before=="TUMPUL" else 1
    blunt = tried>=MINIMUM and entered<=CLOSED*ease*tried and shots<.2*ease*tried and not aimed and not goals
    return "TUMPUL" if blunt else "BIASA",reasons


def attack_grades(stats,before=("","")):
    """The verdict on team a and team b from the figures of the whole match."""
    found = []
    for me,rival,word in zip("ab","ba",before):
        found.append(attack_grade(stats[f"serangan_lengkap_{me}"],stats[f"sampai_kotak_{me}"],
                                  stats[f"tembakan_{me}_laga"],stats.get(f"tembakan_tepat_{me}_laga",0),
                                  stats.get(f"kebobolan_{rival}",0),word,*on_board(stats,me)))
    return found


def pattern(stats,key):
    """The way this team attacks, such as "cepat, lewat kanan", or nothing."""
    parts,seconds = [],stats.get(f"detik_ke_kotak_{key}","")
    if seconds!="" and stats[f"detik_terukur_{key}"]>=TIMED:
        if seconds<=QUICK:
            parts.append("cepat")
        elif seconds>=SLOW:
            parts.append("sabar")
    side = usual(stats,"lewat",key)
    if side:
        parts.append(("lewat " if side=="tengah" else "lewat sayap ")+side)
    return ", ".join(parts)


def leak(stats,key):
    """The side from which this team is broken through, as this team itself sees it."""
    side = usual(stats,"tembus","ba"["ab".index(key)],3)
    return {"kiri":"kanan","kanan":"kiri"}.get(side,side)


def quality_columns(stats,attack,defence):
    """For the CSV, from attack_grades and defence_grades of the same figures."""
    result = {}
    for key,(push,_),(guard,_) in zip("ab",attack,defence):
        result.update({f"serangan_{key}_laga":push,f"pola_serangan_{key}":pattern(stats,key),
                       f"pertahanan_{key}_laga":guard,f"ditembus_dari_{key}":leak(stats,key)})
    return result


def quality_text(columns,names):
    """Short lines, without a team that cannot be judged yet; empty when none can."""
    lines = []
    for title,word,extra,lead in (("SERANGAN","serangan_{}_laga","pola_serangan_{}",""),
                                  ("PERTAHANAN","pertahanan_{}_laga","ditembus_dari_{}","sering ditembus dari "),
                                  ("KIPER","kiper_nilai_{}","kiper_alasan_{}",""),
                                  ("POLA GOL","pola_gol_{}","",""),("POLA TEMBAKAN","pola_tembakan_{}","","")):
        found = []
        for key,name in zip("ab",names):
            verdict,more = columns.get(word.format(key)),columns.get(extra.format(key))
            if verdict:
                found.append(f"{name} {verdict}"+(f" ({lead}{more})" if more else ""))
        if found:
            lines.append(f"{title}:  "+"   |   ".join(found))
    return "\n".join(lines)


def attack_grade_text(name,found,way=""):
    word,reasons = found
    return (f"Serangan {name}: {word or 'belum cukup data'}"+(f"  ·  {', '.join(reasons)}" if reasons else "")
            +(f"  ·  pola: {way}" if way else ""))
