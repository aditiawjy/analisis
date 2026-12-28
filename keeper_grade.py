"""How well each keeper does: saves against goals, apart from the defence in front of him.

Of 105 logged shots 56 had no clear end and only 14 were clearly saved. So an
unclear shot speaks against a bad verdict, as it was no goal, but never for a
good one. The game's own number of shots on target settles it when it was shown.
"""
from bisect import bisect_right


FEWEST = 3          # shots at the keeper before he is judged; two goals or two clear saves also do
PROOF = 3           # clear saves a good keeper needs at least; two without a goal are common for any keeper
SAVED = 3           # clear saves per goal that make a keeper good
KEPT = 2            # and as many keep him good, or the verdict would come and go
EASE = .75          # the same for a bad one: goals per save
BEFORE,AFTER = 6.,3.    # seconds around a goal in which the defence was seen left behind


def exposed(goals,beaten,team,end):
    """Goals against this team right after its defenders were left behind; hardly the keeper's fault."""
    times = sorted(t for t,i in beaten if i==team and t<=end)
    found = 0
    for t,i in goals:
        if i==team and t<=end:
            n = bisect_right(times,t+AFTER)
            found += n>0 and times[n-1]>=t-BEFORE
    return found


def keeper_grade(goals,saves,unclear=0,alone=0,before="",earlier=0):
    """BAGUS, BIASA, JELEK or "", and the reason in words.

    goals: conceded; saves: clearly caught or parried; unclear: shots of which
    is only known that they were no goal; alone: goals after the defence was left behind.
    earlier: goals on the scoreboard that were not watched. Nobody knows how many he saved
    then, so they rule out a good verdict but do not make a bad one.
    """
    kept = saves+unclear
    if goals+kept==0:
        return "",""
    reason = f"{goals} gol dari {goals+kept} tembakan ke kiper"
    if saves:
        reason += f", {saves} diselamatkan"
    if alone:
        reason += f", {alone} gol karena bek dilewati"
    if earlier:
        reason += f", {earlier} gol lain tidak ditonton"
    # A shot that turns out to go wide does not end a verdict at once.
    if goals+kept<FEWEST-bool(before) and goals<2 and saves<2:
        return "",reason
    if saves>=PROOF and saves>=(KEPT if before=="BAGUS" else SAVED)*(goals+earlier):
        return "BAGUS",reason
    blame = goals-alone
    if blame>=2 and blame>=(EASE if before=="JELEK" else 1)*kept:
        return "JELEK",reason
    return "BIASA",reason


def keeper_grades(results,goals,beaten,end,official=None,before=("",""),board=None):
    """The verdict on the keepers of a and b.

    results: the stats of the shot results; goals and beaten: (time, team that suffered).
    official: per team goals on the scoreboard and saves by the game's own count, or None.
    board: goals of a and b on the scoreboard, or None. It is right when it differs from what was watched.
    """
    found = []
    for i,(rival,word) in enumerate(zip("ba",before)):
        saves = sum(results[f"tembakan_{kind}_{rival}_laga"] for kind in ("ditangkap","ditepis"))
        unclear = results[f"tembakan_tak_jelas_{rival}_laga"]
        conceded = sum(team==i and t<=end for t,team in goals)
        earlier = 0
        if board:
            conceded,earlier = min(conceded,board[1-i]),max(0,board[1-i]-conceded)
        if official:
            conceded,earlier,unclear,saves = conceded+earlier if board else official[i][0],0,0,max(saves,official[i][1])
        found.append(keeper_grade(conceded,saves,unclear,min(conceded,exposed(goals,beaten,i,end)),word,earlier))
    return found


def keeper_columns(found):
    return {f"kiper_{name}{key}":value for key,row in zip("ab",found) for name,value in zip(("nilai_","alasan_"),row)}


def keeper_text(name,found):
    word,reason = found
    return f"Kiper {name}: {word or 'belum cukup data'}"+(f"  ·  {reason}" if reason else "")
