"""Big chances: an attacker alone with the keeper, and who won.

Nothing new is measured here; the story of each shot already tells how many
defenders were left. In the logs of 29 and 30 December 2026 the result was clear
for 31 of them, not yet limited by distance: 18 were saved and 12 went in. Crosses, corners, rebounds, free kicks and shots from far out are left out:
there the defence was not beaten by somebody running at the keeper.
"""
from collections import Counter


ALONE = ("LARI SENDIRI","LOLOS","UMPAN TEROBOSAN","BOLA PANJANG","LEWAT TENGAH","SERANGAN CEPAT")
REACH = 22.         # metres to the goal
ASIDE = 12.         # metres beside its middle; from further out hardly anything goes in
SAVED = ("ditangkap","ditepis")
FIELDS = ("satu_lawan_satu","satu_lawan_satu_gol","satu_lawan_satu_digagalkan")


def alone(story):
    """Whether only the keeper was left in front of the one who shot."""
    if not story or story["jenis"] not in ALONE:
        return False
    left,far,aside = (story.get(k) for k in ("bek_depan","jarak","samping"))      # older files lack the last two
    return left is not None and left<1 and (far is None or far<=REACH) and (aside is None or aside<=ASIDE)


def big_chances(patterns,end=float("inf")):
    """Time, attacking team and result of every one, in order."""
    scored = {(t,key) for t,key,_ in patterns.story.goals}
    return sorted((t,key,"gol" if (t,key) in scored else patterns.results.results.get((t,key),"tak_jelas"))
                  for (t,key),story in patterns.story.done.items() if t<=end and alone(story))


def big_chance_stats(patterns,end):
    found = big_chances(patterns,end)
    count = lambda key,kinds=None:sum(k==key and (kinds is None or kind in kinds) for _,k,kind in found)
    return {f"{name}_{key}_laga":count(key,kinds) for key in "ab" for name,kinds in zip(FIELDS,(None,("gol",),SAVED))}


def shooter(patterns,shot):
    i = patterns.form.shooters.get(shot)
    return None if i is None else patterns.form.name(i)


def big_chance_text(patterns,names):
    """Per attacking team how many it had, how many went in, and which keeper stopped whom."""
    found,parts = big_chances(patterns),[]
    for key in "ab":
        own = [(t,kind) for t,k,kind in found if k==key]
        if not own:
            continue
        goals,saved = sum(kind=="gol" for _,kind in own),[t for t,kind in own if kind in SAVED]
        said = [f"{goals} gol"] if goals else []
        if saved:
            who = Counter(filter(None,(shooter(patterns,(t,key)) for t in saved)))
            said.append(f"{len(saved)} digagalkan kiper {patterns.form.keeper('b' if key=='a' else 'a') or ''}".rstrip()
                        +(" ("+", ".join(name+(f" {n}x" if n>1 else "") for name,n in who.most_common())+")" if who else ""))
        rest = len(own)-goals-len(saved)
        if rest:
            said.append(f"{rest} melenceng, diblok, atau belum jelas")
        parts.append(f"{names[key]} {len(own)}x: {', '.join(said)}")
    return "SATU LAWAN SATU DENGAN KIPER:  "+"   |   ".join(parts) if parts else ""


def big_save_text(patterns,now,names):
    """The message right after a keeper won such a duel, or nothing."""
    told = patterns.results.latest(now) and patterns.results.told
    if not told or told[2] not in SAVED:
        return ""
    _,key,kind = told
    last = max((t for t,k in patterns.results.results if k==key),default=None)
    if (last,key,kind) not in big_chances(patterns):
        return ""
    keeper = patterns.form.keeper("b" if key=="a" else "a")
    return (f"PELUANG BESAR GAGAL!  {shooter(patterns,(last,key)) or names[key]} satu lawan satu, "
            f"{kind} kiper {keeper or names['b' if key=='a' else 'a']}")
