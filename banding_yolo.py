"""Manual centres in 640x360. Include visible players including keepers, exclude officials."""
import csv
from pathlib import Path
from time import perf_counter
import imageio_ffmpeg as ff
import numpy as np
from radar import detect_pitch
from detektor_yolo import Yolo

LABELS = {
    "192027": {
        24: ((248,136), [(28,91),(49,75),(151,104),(374,109),(19,158),(252,172),(385,188),(422,177),(437,180),(43,236),(216,248),(431,268)]),
        71: ((241,207), [(51,51),(175,82),(285,68),(293,79),(300,86),(455,108),(274,116),(201,120),(150,122),(188,136),(195,145),(263,182),(246,196)]),
        237: ((494,143), [(35,104),(282,80),(245,146),(330,137),(525,179),(286,195),(86,242),(348,258),(270,348)]),
        281: ((307,97), [(182,96),(245,83),(342,115),(501,118),(635,86),(534,142),(80,143),(241,164),(385,191),(103,206),(68,222),(562,230),(254,281),(6,349)]),
    },
    "193542": {
        216: ((367,106), [(450,49),(464,61),(252,81),(295,124),(337,118),(247,150),(317,156),(352,155),(359,165),(634,161),(430,213),(466,209),(210,292),(562,311)]),
        271: ((380,159), [(287,29),(499,44),(237,66),(420,57),(326,90),(543,101),(215,110),(378,111),(261,173),(347,176),(358,169),(473,157),(575,161),(151,206),(229,201),(269,255),(606,313)]),
    },
    "190533": {
        80: ((294,107), [(225,56),(440,50),(454,48),(476,65),(340,101),(282,112),(133,177),(592,183),(606,176),(600,240),(271,304)]),
        122: ((298,123), [(116,61),(150,87),(288,87),(293,81),(241,118),(464,66),(520,69),(523,149),(630,155),(457,180),(317,190),(545,261),(231,337)]),
        180: ((301,177), [(113,56),(326,38),(330,59),(358,76),(282,75),(117,106),(360,110),(332,135),(384,158),(291,165),(363,184),(223,188),(96,182),(46,248),(402,344)]),
        294: ((341,204), [(285,36),(70,70),(249,67),(464,72),(220,85),(172,98),(107,110),(27,110),(331,111),(432,114),(571,135),(325,150),(337,150),(36,182),(350,191),(215,235),(26,288),(603,274)]),
        354: ((331,171), [(420,27),(414,43),(458,103),(512,111),(433,126),(309,148),(369,156),(382,171),(484,188),(375,206),(384,214),(621,258),(459,336)]),
        506: ((279,165), [(459,55),(553,72),(278,86),(328,107),(365,118),(507,114),(524,121),(511,137),(584,172),(269,187),(306,183),(444,191),(589,225)]),
    }
}


def match(actual, expected, radius):
    pairs = sorted((np.hypot(x-u,y-v),i,j) for i,(x,y) in enumerate(actual)
                   for j,(u,v) in enumerate(expected))
    used, found = set(), set()
    for d,i,j in pairs:
        if d <= radius and i not in used and j not in found:
            used.add(i)
            found.add(j)
    return len(found)


def main():
    model = Yolo()
    output = Path("rekaman/perbandingan_yolo.csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video","frame","metode","label_pemain","deteksi","cocok","bola_ditemukan","bola_cocok","ms"])
        for tag, labels in LABELS.items():
            path, = Path("rekaman").glob(f"*_{tag}_*.mp4")
            frames = ff.read_frames(str(path), output_params=["-frames:v",str(max(labels)+1)])
            meta = next(frames)
            w,h = meta["size"]
            for index, raw in enumerate(frames):
                if index not in labels:
                    continue
                rgb = np.frombuffer(raw,np.uint8).reshape(h,w,3)
                target, expected = labels[index]
                for method in ("lama","yolo"):
                    start = perf_counter()
                    if method == "lama":
                        players, ball, _ = detect_pitch(rgb)
                        balls = [ball] if ball else []
                    else:
                        players, balls = model.detect(rgb)
                    ms = round((perf_counter()-start)*1000,1)
                    writer.writerow([tag,index,method,len(expected),len(players),
                                     match(players,expected,12),len(balls),match(balls,[target],6),ms])
    print(output)


if __name__ == "__main__":
    main()
