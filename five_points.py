"""The five yes-or-no questions of the watching guide, answered for the last minute.

One point for each yes: 0-1 closed, 2 rather closed, 3 medium, 4 open, 5 very open.
It is a way of watching, not a forecast; the guide says so itself. The score of
0 to 100 is worked out separately and is not changed by it.

A question stays open while too little was seen to say no. Then no name is given
to the total, for the missing answers could change it.
"""
from collections import deque
from math import hypot

from exchange import SPAN, played, sure
from possession_tracker import relative
from weak_spots import BEHIND, OUTRUN

IN,OUT = 40.,65.    # metres from the own goal line: between these is midfield
CROSSED = 8.        # seconds in which the ball gets through; longer is patient building up
GAP = 1.5           # seconds without the ball that break it off
SEEN = 3            # pictures of the ball in midfield
CLOSE = 2.5         # metres to an opponent; nearer is pressure
FREE = .25          # share of the pictures with an opponent that near
TOGETHER = 3        # players up front in one attack
OFTEN = 2           # times in a minute that are "often"
BOXES = 3           # attacks into both boxes together, at least one on each side; 7% of the logged minutes
SAME = 6.           # seconds; two signals nearer than this are one chase
ENOUGH = .4         # share of the play with the ball in sight before the answer can be no

QUESTIONS = (("ganti","bergantian"),("tengah","tengah bebas"),("maju","3+ maju"),
             ("kejar","bek mengejar"),("kotak","dua kotak"))
NAMES = "Tertutup","Tertutup","Cenderung tertutup","Sedang","Terbuka","Sangat terbuka"


class Midfield:
    """Times the ball was brought through midfield with no opponent near it."""
    def __init__(self):
        self.done = []          # time, team
        self.seen = deque()     # times with the ball in sight
        self.clear()

    def clear(self):
        self.start = [None,None]    # per team when the ball was last behind midfield
        self.rows = [[],[]]         # per team its pictures since: an opponent near, who touched it
        self.last = None

    def observe(self,now,touch,ball,players,people,way,stop=False):
        """ball, players (team, x, y) and people (x, y) in metres; way: +1 when team 0 attacks to the right, None while unsure."""
        if stop or not way or self.last is not None and now-self.last>GAP:
            self.clear()
        if stop or not way or ball is None:
            return
        self.last = now
        self.seen.append(now)
        while self.seen[0]<now-185:
            self.seen.popleft()
        for team in (0,1):
            depth = relative(ball[0],way if team==0 else -way)
            if depth<=IN:
                self.start[team],self.rows[team] = now,[]
            elif self.start[team] is None:
                continue
            elif depth<OUT:
                mates = [(x,y) for i,x,y in players if i==team]
                # Somebody whose shirt was not recognised may be an opponent.
                near = any(hypot(x-ball[0],y-ball[1])<=CLOSE for x,y in people
                           if all(hypot(x-u,y-v)>.8 for u,v in mates))
                self.rows[team].append((near,touch))
            else:
                rows,start = self.rows[team],self.start[team]
                self.start[team],self.rows[team] = None,[]
                own,other = (sum(k==i for _,k in rows) for i in (team,1-team))
                # The other side playing the ball back crosses midfield the same way.
                if len(rows)>=SEEN and now-start<=CROSSED and own>other and sum(near for near,_ in rows)<=FREE*len(rows):
                    self.done.append((now,team))


def chases(weak,start,end):
    """Moments in which defenders ran after an attacker."""
    count,last = 0,float("-inf")
    for t in sorted(row[0] for row in weak.fired if row[1] in (BEHIND,OUTRUN) and start<row[0]<=end):
        count += t-last>=SAME
        last = t
    return count


def five_points(patterns,end,opening):
    """The answers as YA, TIDAK or empty. opening is what exchange() found for the same minute."""
    result = {"poin_"+key:"" for key,_ in QUESTIONS}
    result.update(poin="",poin_terjawab=0,poin_arti="")
    start = end-SPAN
    if not sure(patterns.tracker):
        return result
    playing = played(patterns,start,end)
    sight = sum(start<t<=end for t in patterns.midfield.seen)
    pictures = sum(start<row[0]<=end and not row[4] for row in patterns.quality)
    enough = playing>=SPAN/2 and sight>=ENOUGH*pictures
    boxes = [sum(start<t<=end and k==key and patterns.entries.origin(t,k,end)=="serangan" for t,k in patterns.entries.events) for key in "ab"]
    yes = dict(ganti=opening.get("saling_serang") in ("YA","CEPAT"),
               tengah=sum(start<t<=end for t,_ in patterns.midfield.done)>=OFTEN,
               maju=sum(start<t<=end and n>=TOGETHER for t,_,n in patterns.support.done)>=OFTEN,
               kejar=chases(patterns.weak,start,end)>=OFTEN,
               kotak=min(boxes)>=1 and sum(boxes)>=BOXES)
    answers = {key:"YA" if found else "TIDAK" if enough else "" for key,found in yes.items()}
    known = sum(map(bool,answers.values()))
    if not known:
        return result
    points = sum(word=="YA" for word in answers.values())
    result.update({"poin_"+key:word for key,word in answers.items()},poin=points,poin_terjawab=known)
    if known==len(QUESTIONS):
        # One side pressing on and on is not open play, however many points it gets.
        alone = opening.get("menyerang_sendiri")
        result["poin_arti"] = ("Tekanan satu arah · "+patterns.tracker.teams["ab".index(alone)] if alone and points>=2
                               else NAMES[points])
    return result


def points_text(reading,names=None):
    """One line with the total and every answer; empty when nothing could be answered."""
    if not reading.get("poin_terjawab"):
        return ""
    marks = "  ".join({"YA":"✓","TIDAK":"✗"}.get(reading["poin_"+key],"?")+" "+text for key,text in QUESTIONS)
    word,_,team = reading["poin_arti"].partition(" · ")
    if team:
        word += f" {(names or {}).get(team) or team}"
    missing = len(QUESTIONS)-reading["poin_terjawab"]
    return f"POIN {reading['poin']}/5  ·  {word.upper() if word else f'{missing} belum terbaca'}  ·  {marks}"
