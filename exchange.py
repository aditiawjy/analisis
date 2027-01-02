"""End-to-end play: both teams attacking in turn, read from the attacks themselves.

Runs of players are missed when the camera swings quickly, which is exactly when
play goes from one end to the other. The ball reaching the two ends in turn still
shows it, also when less than half of the running could be measured.
"""
from statistics import median

from defense_tracker import AGAIN



def saba_openness(score,turns,runners,entries,shots,min_runners=2,min_turns=2):
    """Calibrated on 60 s SABA windows. Evidence is per end, never summed as chances."""
    direct = [entry>0 or shot>0 for entry,shot in zip(entries,shots)]
    threat = [seen or (count or 0)>=min_runners for seen,count in zip(direct,runners)]
    if all(direct) or (all(threat) and turns>=min_turns):
        return max(65,score),"Ancaman di kedua kotak"
    if not all(threat) and any(count=="" and not hit for count,hit in zip(runners,direct)):
        return min(64,score),"Cakupan kotak terbatas"
    if sum(threat)==1:
        return min(64,score),"Ancaman di satu sisi"
    if all(threat):
        return min(64,score),"Belum konsisten bergantian"
    return min(64,score),"Ancaman dua arah belum terlihat"


ONLY = "Baru satu sisi"      # followed by the shirt colour of the team seen to threaten


def saba_seen(runners,entries,shots):
    """What is certain although too little running was measured: a threat that was seen has happened.

    One that was not seen may have been missed, so this never says that play is closed. Of the 19
    labelled minutes the ball and the shots alone found 2 of the 5 open ones, and none wrongly.
    """
    direct = [entry>0 or shot>0 for entry,shot in zip(entries,shots)]
    threat = [seen or (count or 0)>=2 for seen,count in zip(direct,runners)]
    return "ab" if all(direct) else "ab"[threat.index(True)] if sum(threat)==1 else ""


def saba_text(p,reading,names):
    """Describe the same completed minute as the score, with recent shot context."""
    if not p.form.saba_active or not reading["dasar_keterbukaan"] or p.last is None:
        return ""
    teams = p.tracker.teams
    if not teams or len(teams)!=2:
        return ""
    recent = p.shots.during(p.last-30,p.last)
    text = " · ".join(f"{names.get(team) or team} {recent[key]}" for team,key in zip(teams,"ab"))
    basis = reading["dasar_keterbukaan"]
    if basis.startswith(ONLY):
        team = basis.split(" · ")[-1]
        basis = f"Baru {names.get(team) or team} yang terlihat mengancam"
    return f"SABA · {basis} · Tembakan 30 dtk · {text}"


SPAN = 60.          # seconds looked back on
SWITCHES = 2        # attack, answer, and attack again; in the logs 13% of the minutes
FAST = 3            # this many in a minute is quick: 2% of the minutes
QUICK = 12.         # seconds from the start of one attack to that of the next that are quick at any count
ANSWER = 8.         # an attack this soon after the other side's is an answer to it
ALONE = 2           # separate attacks by one team, and none by the other, are one-way play
FRESH = 12.         # and is called one for this long


def sure(tracker):
    mode = tracker.orientation
    return bool(len(tracker.teams or ())==2 and (mode.manual or (mode.confirmed and not mode.conflict)))


def turns(patterns,start,end):
    """What one team does in a row is one turn: [start, team, last sign, attacks, start of the last attack]."""
    if not sure(patterns.tracker):
        return []
    signs = []
    for key,attacks in patterns.attacks.during(start,end,patterns.tracker.direction).items():
        for a in attacks:
            # One picture of the ball up front, taken over at once, is no attack.
            if a.best or a.entered is not None:
                signs.append((a.began,key,end if a.ended is None else min(a.ended,end)))
    signs += [(t,k,t) for t,k in patterns.entries.events
              if start<t<=end and patterns.entries.origin(t,k,end)=="serangan"]
    signs += [(t,k,t) for t,k,_ in patterns.shots.done if start<t<=end]
    found = []
    for t,key,last in sorted(signs):
        if found and found[-1][1]==key:
            if t>found[-1][2]+AGAIN:
                found[-1][3:] = found[-1][3]+1,t
            found[-1][2] = max(found[-1][2],last)
        else:
            found.append([t,key,last,1,t])
    return found


def played(patterns,start,end):
    """Seconds of play, without replays and other pauses."""
    total,previous = 0.,None
    for t,_,_,_,pause in patterns.quality:
        if t>end:
            break
        if t>start and not pause and previous is not None:
            total += min(.35,t-max(previous,start))
        previous = t
    return total


def exchange(patterns,end):
    """Whether the teams attacked in turn in the last minute, how often it switched and how quickly."""
    result = dict(saling_serang="",ganti_serangan="",jarak_serangan="",menyerang_sendiri="")
    start = end-SPAN
    if not sure(patterns.tracker) or played(patterns,start,end)<SPAN/2:
        return result
    found = turns(patterns,start,end)
    switches = max(0,len(found)-1)
    result.update(saling_serang="TIDAK",ganti_serangan=switches)
    if len(found)==1 and found[0][3]>=ALONE:
        key = found[0][1]
        # The ball in the other box may have been an attack that was not recognised.
        if not any(start<t<=end and k!=key and patterns.entries.origin(t,k,end)=="tak_pasti"
                   for t,k in patterns.entries.events):
            result["menyerang_sendiri"] = key
    if switches:
        swing = median(played(patterns,a[4],b[0]) for a,b in zip(found,found[1:]))
        result["jarak_serangan"] = round(swing,1)
        if switches>=SWITCHES:
            fast = switches>=FAST or swing<=QUICK
            result["saling_serang"] = "CEPAT" if fast else "YA"
    return result


def answering(patterns,now,team):
    """The team attacking now does so straight after an attack by the other."""
    found = turns(patterns,now-30,now)
    if len(found)<2 or found[-1][1]!="ab"[team] or now-found[-1][2]>ANSWER:
        return False
    if now-found[-1][0]>FRESH:      # by now it may be a later attack of the same turn
        return False
    return found[-1][0]-found[-2][2]<=ANSWER


def exchange_text(reading):
    """For the line about the last minute; empty when there is nothing to tell."""
    word = reading.get("saling_serang")
    if word not in ("YA","CEPAT"):
        return ""
    return (f"SALING SERANG{' CEPAT' if word=='CEPAT' else ''}  ·  berganti {reading['ganti_serangan']} kali, "
            f"jarak antar serangan {reading['jarak_serangan']:.0f} detik")
