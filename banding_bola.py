"""Replay the same labelled matches and GRE-COL clip, without live OCR."""
import csv
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np

from analisis_video import pitch_visible
from banding_yolo import LABELS, match
from detektor_yolo import Football, Yolo
from radar import BallTracker, TeamEvents, detect_pitch, jersey_groups

ROOT = Path(__file__).parent / "rekaman"


def frames(path):
    reader = ff.read_frames(str(path))
    w, h = next(reader)["size"]
    try:
        for index, data in enumerate(reader):
            yield index, np.frombuffer(data, np.uint8).reshape(h, w, 3)
    finally:
        reader.close()


def main():
    model = Football()
    with (ROOT / "uji_bola.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["video","frame","metode","kandidat","cocok_6px"])
        for tag, labels in LABELS.items():
            path, = ROOT.glob(f"*_{tag}_*.mp4")
            for i, a in frames(path):
                if i not in labels:
                    continue
                target = labels[i][0]
                _, ball, _ = detect_pitch(a)
                _, candidates = model.detect(a)
                for mode, points in [("visual",[ball] if ball else []), ("football",candidates)]:
                    writer.writerow([tag,i,mode,len(points),match(points,[target],6)])
                if i == max(labels):
                    break
    path, = ROOT.glob("*_195422_*.mp4")
    hybrid = Yolo()
    events = [TeamEvents(), TeamEvents()]
    tracks = [BallTracker(), BallTracker()]
    with path.with_suffix(".football.csv").open("w",newline="",encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["frame","mode","pemain","bola","estimasi"])
        for i,a in frames(path):
            if i % 3:
                continue
            if not pitch_visible(a):
                tracks = [BallTracker(), BallTracker()]
                for event in events:
                    event.reset_track()
                continue
            for j, (players, balls) in enumerate(((hybrid.detect(a)[0],None), model.candidates(a))):
                ps,b,n = detect_pitch(a,tracks[j],i/10,players,balls)
                e = events[j]
                e.observe(i/10,jersey_groups(a,ps),b,n,"GRE vs COL",1)
                writer.writerow([i,["hybrid","football"][j],len(ps),b,e.side or "unknown"])
    for e in events:
        print(e.samples)


if __name__ == "__main__":
    main()
