"""How fast the match has been lately, steady enough to read as one word.

It tells lively matches from slow ones. It does not announce a goal: in 847
logged minutes a fast one was followed by a shot no more often than a slow one.
"""
from collections import deque

SPAN = 16           # quarter-minutes looked back on, so four minutes
NEEDED = 4          # of these must have been measured
FAST,SLOW = 60,50   # in the logs 29% of the time is fast and 14% slow
STILL = 2           # a word stays until the tempo is this far back over its limit


class Pace:
    def __init__(self):
        self.reset()

    def reset(self):
        self.values = deque(maxlen=SPAN)
        self.word,self.value = "",None

    def add(self,index):
        """index: the tempo of 15 seconds of play, or None for a pause."""
        self.values.append(index)
        known = [v for v in self.values if v is not None]
        if len(known)<NEEDED:
            self.word,self.value = "",None
            return
        self.value = sum(known)/len(known)
        if self.value>=FAST-(STILL if self.word=="CEPAT" else 0):
            self.word = "CEPAT"
        elif self.value<SLOW+(STILL if self.word=="LAMBAT" else 0):
            self.word = "LAMBAT"
        else:
            self.word = "SEDANG"

    def stats(self):
        return dict(tempo_laga=self.word,angka_tempo_laga="" if self.value is None else round(self.value))


def pace_text(row):
    word = row.get("tempo_laga")
    return f"TEMPO {word} ({row['angka_tempo_laga']})" if word else "TEMPO belum terbaca"
