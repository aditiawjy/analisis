"""Read separate, explicitly labelled totals and shots on target."""
import csv
import re
import subprocess

import numpy as np


LABELS = {"total shots", "shots", "total tembakan", "jumlah tembakan", "tembakan"}


SOT_LABELS = {"shots on target", "shot on target", "shots on goal", "shots on tgt",
              "tembakan tepat sasaran", "tendangan tepat sasaran", "tepat sasaran",
              "tembakan ke gawang", "on target", "sot"}


def parse_shots(tsv, labels=LABELS):
    # Sparse OCR often puts the left number, title and right number on separate lines.
    words = []
    for item in csv.DictReader(tsv.splitlines(), delimiter="\t"):
        text = item["text"].strip().lower()
        if text:
            height = int(item["height"])
            words.append((int(item["left"]), int(item["top"]) + height / 2,
                          height, text, float(item["conf"])))
    matches = set()
    for _, y, height, text, _ in words:
        if not any(text in label.replace(" ", "") for label in labels):
            continue
        line = sorted(w for w in words if abs(w[1] - y) <= .7 * height)
        if len(line) < 3 or min(line[0][4],line[-1][4]) < 50:
            continue
        # Tesseract sometimes joins "Shots on" into "Shotson" and assigns
        # low word confidence. Require a complete label and confident digits.
        if labels == LABELS and min(w[4] for w in line) < 50:
            continue
        if "".join(w[3] for w in line[1:-1]) not in {label.replace(" ","") for label in labels}:
            continue
        numbers = (line[0][3], line[-1][3])
        if all(re.fullmatch("[0-9]{1,2}", n) for n in numbers):
            matches.add(tuple(map(int, numbers)))
    return matches.pop() if len(matches) == 1 else None


def read_panel(tool, frame):
    pixels = np.asarray(frame)
    gray = pixels[:, :, 1]
    h, w = gray.shape
    result = subprocess.run(
        [tool, "stdin", "stdout", "--psm", "6", "tsv"],
        input=f"P5\n{w} {h}\n255\n".encode() + gray.tobytes(),
        capture_output=True, timeout=4, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return parse_panel(result.stdout.decode(errors="replace"))


def combined_row(tsv):
    """PES format: 8 (3) Shots (On Target) 5 (1)."""
    rows = [r for r in csv.DictReader(tsv.splitlines(), delimiter="\t") if r["text"].strip()]
    found = set()
    for label in rows:
        if label["text"].lower() not in ("shots","tembakan"):
            continue
        def middle(r):
            return int(r["top"]) + int(r["height"])/2
        line = sorted((r for r in rows if abs(middle(r)-middle(label)) <= .7*int(label["height"])),
                      key=lambda r:int(r["left"]))
        if min(float(r["conf"]) for r in line) < 50:
            continue
        text = "".join(r["text"].lower() for r in line)
        m = re.fullmatch(r"(\d{1,2})\((\d{1,2})\)(?:shots\(ontarget\)|tembakan\(tepatsasaran\))(\d{1,2})\((\d{1,2})\)",text)
        if m:
            a,b,c,d = map(int,m.groups())
            if b<=a and d<=c:
                found.add(((a,c),(b,d)))
    return found.pop() if len(found)==1 else None


def parse_panel(tsv):
    total = parse_shots(tsv)
    sot = parse_shots(tsv, SOT_LABELS)
    if total is None and sot is None:
        combined = combined_row(tsv)
        if combined:
            total, sot = combined
    if total and sot and any(a>b for a,b in zip(sot,total)):
        sot = None
    return {"official":total, "sot":sot}


class PanelReader:
    def __init__(self):
        self.pending = None
        self.match = None
        self.candidate = None
        self.previous = {}
        self.next_scan = 0

    def reset(self, number):
        self.match = number
        self.candidate = None
        self.previous = {}
        self.next_scan = 0
        # Invalidate the old result even if Tesseract is already running.
        self.pending = None

    def poll(self, worker, live, frame, elapsed, pitch):
        if self.match != live.board.number:
            self.reset(live.board.number)
        if not live.tesseract:
            return
        if self.pending is not None:
            if not self.pending.done():
                return
            job, self.pending = self.pending, None
            try:
                pair = job.result()
            except (OSError, subprocess.SubprocessError, ValueError, KeyError):
                self.candidate = None
                self.previous.clear()
                self.next_scan = elapsed + 3
                return
            legacy = not isinstance(pair, dict)
            readings = {"official": pair} if legacy else pair
            updates = {}
            for key, value in readings.items():
                old = getattr(live, key, ("",""))
                if value and value == self.previous.get(key) and value != old:
                    if old == ("","") or all(a >= b for a,b in zip(value, old)):
                        updates[key] = value
            self.previous = readings
            self.candidate = next((v for k,v in readings.items()
                                   if v and v != getattr(live,k,("",""))), None)
            if updates:
                return updates["official"] if legacy else updates
        if elapsed >= self.next_scan:
            self.pending = worker.submit(read_panel, live.tesseract, frame)
            self.next_scan = elapsed + (.8 if self.candidate or not pitch else 2)
