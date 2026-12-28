"""How well each team defends: balls lost at the back, free attackers, and a verdict.

Team "a" and "b" always name the defending team here. The verdict rests on
several signs at once and stays empty while too few attacks were seen.
"""
from collections import deque
from math import hypot

from possession_tracker import relative


THIRD = 35.         # own third, in metres from the own goal line
STILL_NEAR = 45.    # the rival wins the ball no further away than this
FREE = 4.           # metres to the nearest other person of an attacker left alone
BOX_DEPTH = 16.5
BOX_HALF = 20.16
MINIMUM = 4         # finished attacks before giving a verdict
# Shares of the attacks. In 59 logged teams that faced four or more attacks a
# quarter let 73% into the box, allowed a shot in 40%, or left an attacker alone
# in 56%; a quarter let in 43% or less.
OFTEN,CLOSED,CROWDED,LONELY = .75,.45,.4,.6
LATE = 60           # minutes; from here on a clean sheet speaks for the defence
KEEP = .75          # a verdict stays while its signs are this near, or it would come and go


class DefenceRecord:
    def __init__(self):
        self.losses = []     # time, team that lost the ball in its own third
        self.free = []       # time, team that left an attacker alone in its box
        self.clear()

    def clear(self):
        """Nothing is joined across a pause or a change of direction."""
        self.touches = deque()     # time, team, distance from the goal of team 0
        self.alone = {0:[],1:[]}   # times at which an attacker of the rival was free

    def observe(self,now,touch,ball,players,people,direction,stop=False):
        """ball, players (team, x, y) and people (x, y) are in metres.

        people are all persons on the pitch, also those of an unknown team.
        direction is None while unsure.
        """
        if stop or not direction:
            self.clear()
            return
        while self.touches and now-self.touches[0][0]>8:
            self.touches.popleft()
        if touch is not None and ball is not None:
            self.touches.append((now,touch,relative(ball[0],direction)))
            self.lost(now,touch)
        if ball is not None:
            for team in (0,1):
                self.unmarked(now,team,ball,players,people,direction if team==0 else -direction)

    def lost(self,now,winner):
        """The defence had the ball at the back and the rival took it there."""
        loser = 1-winner
        rows = [(t,team,d if loser==0 else 105-d) for t,team,d in self.touches]
        won = []
        while rows and rows[-1][1]==winner:
            won.append(rows.pop())
        had = []
        while rows and rows[-1][1]==loser and (not had or had[-1][0]-rows[-1][0]<=1.5):
            had.append(rows.pop())
        # One touch each way is a duel, not possession.
        if (len(won)<2 or won[0][0]-won[-1][0]<.3 or len(had)<3 or had[0][0]-had[-1][0]<1
                or won[-1][0]-had[0][0]>3 or had[0][2]>THIRD or won[-1][2]>STILL_NEAR):
            return
        if not any(team==loser and now-t<8 for t,team in self.losses[-3:]):
            self.losses.append((now,loser))

    def unmarked(self,now,team,ball,players,people,way):
        """An attacker in the box of this team with nobody near him, for a while.

        A marker close to him is easily missed or takes on his colour, so any
        other person nearby counts, not only a known defender.
        """
        times = self.alone[team]
        if relative(ball[0],way)>THIRD:
            times.clear()
            return
        rivals = [(x,y) for i,x,y in players
                  if i!=team and 0<=relative(x,way)<=BOX_DEPTH and abs(y-34)<=BOX_HALF]
        # The man himself is the one person at no distance.
        found = len(people)>=8 and any(sum(hypot(x-u,y-v)<FREE for u,v in people)<=1 for x,y in rivals)
        if times and now-times[-1]>.6:
            times.clear()
        if not found:
            return
        times.append(now)
        if len(times)>=4 and times[-1]-times[0]>=.6 and not any(i==team and now-t<8 for t,i in self.free[-3:]):
            self.free.append((now,team))

    def stats(self,end):
        return {f"{name}_{key}":sum(team==i and t<=end for t,team in rows)
                for name,rows in (("bola_hilang_belakang",self.losses),("lawan_bebas_di_kotak",self.free))
                for i,key in enumerate("ab")}


def enough(tried,shots,goals):
    """Shots and goals also tell something when the ball was hardly followed before them."""
    return tried>=MINIMUM or shots>=3 or goals>=2


def heavy(goals,tried,board=None,minute=None,late=LATE):
    """More goals than the attacks that were followed explain, or than the minute on the clock does."""
    if board is not None and (board>=3 or board==2 and minute is not None and minute<late):
        return True
    return goals>=2 and goals>=.15*tried


def goalless(board,minute,late=LATE):
    """Whether the scoreboard still shows no goal after an hour.

    SRB led 3-0 after 91 minutes, while all six attacks of the last half hour
    reached its box. That is not a weak defence, nor a sharp attack.
    """
    return board==0 and minute is not None and minute>=late


def grade(tried,entered,shots,lost,free,goals=0,beaten=0,before="",board=None,minute=None):
    """KUAT, BIASA, RAPUH or "", and the reasons in words. before: the verdict until now.

    goals were seen going in; board is what the scoreboard says, so also those
    from before the app was watching. 48 of 69 logged matches had such goals.
    """
    reasons,seen = [],goals
    if board is not None:
        goals,seen = board,min(goals,board)
    if goals:
        reasons.append(f"kebobolan {goals} gol")
    if tried:
        reasons.append(f"{entered} dari {tried} serangan lawan masuk kotak")
    if shots:
        reasons.append(f"{shots} tembakan lawan")
    if lost:
        reasons.append(f"{lost} kali kehilangan bola di belakang")
    if free:
        reasons.append(f"{free} kali membiarkan lawan bebas di kotak")
    if beaten:
        reasons.append(f"{beaten} kali lawan lolos dari bek")
    if not enough(tried,shots,goals):
        return "",reasons
    # Mistakes add up over a match, so they are measured per attack.
    ease = KEEP if before=="RAPUH" else 1/KEEP if before=="KUAT" else 1
    signs = (tried>=MINIMUM and entered>=min(1,OFTEN*ease)*tried,shots>=2 and shots>=CROWDED*ease*tried,
             lost>=2 and lost>=.25*ease*tried,free>=2 and free>=LONELY*ease*tried,
             beaten>=2 and beaten>=.25*ease*tried,goals>=2)
    late = LATE/KEEP if before=="RAPUH" else LATE
    if heavy(seen,ease*tried,board,minute,late) or sum(signs)>=2 and not goalless(board,minute,late):
        return "RAPUH",reasons
    closed = CLOSED/KEEP if before=="KUAT" else CLOSED
    strong = tried>=MINIMUM and entered<=closed*tried and not any(signs) and not goals
    if before=="RAPUH" or before=="KUAT" and not strong:
        return grade(tried,entered,shots,lost,free,seen,beaten,"",board,minute)    # the old verdict is gone, so judged afresh
    return "KUAT" if strong else "BIASA",reasons


def on_board(stats,key):
    """The goals of one team on the scoreboard and the minute, or None for what is not known."""
    return tuple(None if v in (None,"") else int(v) for v in (stats.get(f"gol_papan_{key}"),stats.get("menit_papan")))


def defence_grades(stats,before=("","")):
    """The verdict on team a and team b from the figures of the whole match.

    serangan_lengkap also has the attacks of which only the ball going into the
    box was seen, as after a corner. Without them a defence looks too strong.
    """
    found = []
    for me,rival,word in zip("ab","ba",before):
        found.append(grade(stats.get(f"serangan_lengkap_{rival}",stats[f"serangan_dicoba_{rival}"]),
                           stats.get(f"sampai_kotak_{rival}",stats[f"serangan_masuk_{rival}"]),
                           stats[f"tembakan_{rival}_laga"],stats[f"bola_hilang_belakang_{me}"],
                           stats[f"lawan_bebas_di_kotak_{me}"],stats.get(f"kebobolan_{me}",0),
                           stats.get(f"bek_ketinggalan_{me}",0),word,
                           *on_board(stats,rival)))
    return found


def grade_text(name,found,leak=""):
    word,reasons = found
    return (f"Pertahanan {name}: {word or 'belum cukup data'}"+(f"  ·  {', '.join(reasons)}" if reasons else "")
            +(f"  ·  sering ditembus dari {leak}" if leak else ""))
