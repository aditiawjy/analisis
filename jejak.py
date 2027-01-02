"""Where the ball and the men were, as numbers only, to try the rules again after a match.

No picture and nothing else of the screen is kept: only metres on the pitch,
the team on the ball, and the shots. `python jejak.py` replays the newest file
and lists every ball lost, with the reason when it was no interception.
"""
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

EVERY = 15.         # seconds between two writes; each part can be read by itself, so a crash loses only the last one
KEEP = 20           # files; about 5 MB an hour each
ENDING = "_gerak.jsonl.gz"


def place(point):
    return None if point is None else [round(float(v),1) for v in point]


class Trail:
    """The rows not written yet."""
    def __init__(self):
        self.rows = []
        self.shots = 0
        self.written = float("-inf")
        self.failed = False

    def add(self,now,touch,owner,reason,ball,players,people,way,stop,shots):
        self.shots = min(self.shots,len(shots))         # another match began
        new,self.shots = [[round(t,2),key] for t,key,*_ in shots[self.shots:]],len(shots)
        self.rows.append(dict(t=round(now,2),k=touch,o=owner,r=reason,b=place(ball),m=[[i,*place((x,y))] for i,x,y in players],
                              p=[place(point) for point in people],w=way,s=int(bool(stop)),h=new))

    def save(self,path,now,match,teams,everything=False):
        """Add what is new to the file. match and teams stand in the first line of every part."""
        if not self.rows or not everything and 0<=now-self.written<EVERY:
            return
        self.written = now
        head = dict(laga=match,tim=list(teams or ()),mulai=time.time()-now)        # add it to t for the time of day
        text = "\n".join(json.dumps(row,separators=(",",":"),ensure_ascii=False) for row in (head,*self.rows))+"\n"
        try:
            fresh = not path.exists()
            with path.open("ab") as file:
                file.write(gzip.compress(text.encode("utf-8")))
            if fresh:
                for old in sorted(path.parent.glob("analisis_*"+ENDING))[:-KEEP]:
                    old.unlink(missing_ok=True)
        except OSError as error:
            if not self.failed:
                print(f"Gagal menyimpan catatan gerak: {error}",flush=True)
            self.failed = True
        self.rows = []


def read(path):
    """Every row with the head that belongs to it."""
    head = {}
    with gzip.open(path,"rt",encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if "laga" in row:
                head = row
            else:
                yield head,row


def replay(path):
    """The rules of now on the numbers of then: per match its interceptions and duels, with the clock."""
    from dribbles import Dribbles
    from duels import Duels
    from interceptions import Interceptions
    from missed_cuts import MissedCuts
    found = {}
    for head,row in read(path):
        one = found.setdefault(head["laga"],dict(tim=head["tim"],mulai=head["mulai"],cuts=Interceptions(),duels=Duels(),dribbles=Dribbles(),missed=MissedCuts(),shots=[],seen=Counter()))
        one["tim"] = head["tim"] or one["tim"]
        one["shots"] += [tuple(shot) for shot in row["h"]]
        now,ball = row["t"],row["b"] and tuple(row["b"])
        men = [tuple(m) for m in row["m"]]
        one["cuts"].observe(now,row["k"],ball,men,[tuple(p) for p in row["p"]],one["shots"],bool(row["s"]))
        one["duels"].observe(now,row["k"],ball,men,row["w"],bool(row["s"]))
        one["dribbles"].observe(now,row["k"],ball,men,row["w"],bool(row["s"]))
        one["missed"].observe(now,row["k"],ball,men,row["w"],bool(row["s"]))
        one["seen"]["jeda" if row["s"] else "ada yang pegang" if row["k"] is not None else row["r"] or "tidak diketahui"] += 1
        one["last"] = now
    for one in found.values():
        one["cuts"].settle(one["last"]+9,one["shots"])
    return found


def main():
    files = sorted((Path(__file__).with_name("rekaman")).glob("analisis_*"+ENDING))
    path = Path(sys.argv[1]) if len(sys.argv)>1 else files[-1] if files else None
    if path is None:
        print("Belum ada catatan gerak. Buka monitor dan tonton satu laga dulu.")
        return
    print(path.name)
    for match,one in replay(path).items():
        teams,cuts = one["tim"] or ["Tim A","Tim B"],one["cuts"]
        total = sum(one["seen"].values())
        print(f"\nLaga {match}: {' - '.join(teams)}")
        print("Gambar: "+", ".join(f"{word} {100*n/total:.0f}%" for word,n in one["seen"].most_common()))
        print("Interception: "+", ".join(f"{name} {sum(i==k for _,i in cuts.done)}" for k,name in enumerate(teams)))
        print("Bola hilang: "+", ".join(f"{name} {n}" for name,n in zip(teams,cuts.losses(float('inf')).values())))
        print("Gagal memotong: "+", ".join(f"{name} "+(" ".join(time.strftime("%H:%M:%S",time.localtime(one["mulai"]+t)) for t,i in one["missed"].done if i==k) or "0")
                                           for k,name in enumerate(teams)))
        print("Bek dilewati: "+", ".join(f"{name} "+(" ".join(time.strftime("%H:%M:%S",time.localtime(one["mulai"]+t)) for t,i in one["duels"].lost if i==k) or "0")
                                         for k,name in enumerate(teams)))
        for t,team,length,seconds,why in cuts.log:
            cut = any(winner==1-team and abs(at-t)<=3 for at,winner in cuts.done)
            print(time.strftime("%H:%M:%S",time.localtime(one["mulai"]+t)),teams[team],"" if length is None else f"{length:.0f} m",
                  f"{seconds:.1f} dtk","INTERCEPTION" if cut else why)


if __name__=="__main__":
    main()
