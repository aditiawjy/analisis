"""One signal with a number per player: his chance to score, his errors of late, the saves of the keeper.

The chance that a team scores again is shared among its players by position and shots. In 17 logged goals
with a known scorer 12 were by forwards, 5 by midfielders and none by defenders; he was among the three
highest of his team 11 times, where guessing gives 5. Few goals, so this tells who is likelier and no more.
"""
from player_form import comma

PLACES = {"d":3.,"t":1.5,"b":.5}
UNKNOWN = 1.5       # somebody whose position is not known, or whose name did not come up yet
START = 2.          # how many shots the position is worth
OUTFIELD = 10
TOP = 3


def shares(rows,key):
    """The part of the goals of this team each of its players is expected to score, by index."""
    mine = [r for r in rows if r["team"]==key and not r["keeper"] and r["position"][0]!="k"]
    weights = {r["index"]:START*PLACES.get(r["position"][0],UNKNOWN)+r["did"].get("tembakan",0) for r in mine}
    total = sum(weights.values())+START*UNKNOWN*max(0,OUTFIELD-len(mine))
    return {i:w/total for i,w in weights.items()}


def signals(rows,lately,chances):
    """Per player by index: goal (percent until the end, None when unknown), top, wrong, change and saves.

    chances: percent that team a and b score again. rows, lately: PlayerForm.roster and lately.
    """
    recent,found = {(r["team"],r["name"],r["number"]):r for r in lately or ()},{}
    for key in "ab":
        part,chance = shares(rows,key),chances.get(key)
        mine = []
        for r in rows:
            if r["team"]!=key:
                continue
            did,late = r["did"],recent.get((key,r["name"],r["number"]),{})
            goal = None if chance is None or r["index"] not in part else 100*(1-(1-min(chance,99)/100)**part[r["index"]])
            kept = did.get("tahan",0),did.get("tahan",0)+did.get("kebobolan",0)
            row = dict(team=key,name=r["name"],number=r["number"],goal=goal,top=False,wrong=late.get("wrong",0) if late.get("kind")=="salah" else 0,
                       change=late.get("change",0) if late.get("kind") in ("naik","turun") else 0,saves=kept if r["keeper"] and kept[1] else None)
            found[r["index"]] = row
            if goal is not None:
                mine.append(row)
        for row in sorted(mine,key=lambda r:-r["goal"])[:TOP]:
            row["top"] = True
    return found


def signal_text(signal):
    """For the list: GOL 14%  SALAH 3x, or TAHAN 3/3 for a keeper."""
    parts = [f"GOL {signal['goal']:.0f}%"] if signal["goal"] is not None else []
    if signal["saves"]:
        parts.append("TAHAN {}/{}".format(*signal["saves"]))
    if signal["wrong"]:
        parts.append(f"SALAH {signal['wrong']}x")
    elif signal["change"]:
        parts.append(f"{'NAIK +' if signal['change']>0 else 'TURUN -'}{comma(abs(signal['change']))}")
    return "  ".join(parts)


def signals_text(found,names):
    """The likeliest scorers of both teams in one line, "" while the chance is unknown."""
    teams = []
    for key in "ab":
        best = sorted((r for r in found.values() if r["team"]==key and r["top"]),key=lambda r:-r["goal"])
        if best:
            teams.append(f"{names[key]} "+", ".join(f"{r['name']} {r['goal']:.0f}%" for r in best))
    return "SINYAL GOL PEMAIN:  "+"   |   ".join(teams) if teams else ""


def signals_list(found,key):
    """For the log: H. KANE (9) 14; GREALISH (11) 12."""
    return "; ".join(f"{r['name']} ({r['number']}) {r['goal']:.0f}" for r in
                     sorted((r for r in found.values() if r["team"]==key and r["goal"] is not None),key=lambda r:-r["goal"]))
