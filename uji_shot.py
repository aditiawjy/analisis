"""Bandingkan tembakan berlabel dengan catatan aplikasi."""
import argparse
import csv
from datetime import datetime
from pathlib import Path


def read(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: kolom kurang: {', '.join(sorted(missing))}")
        return list(reader)


def clock(value):
    t = datetime.strptime(value.strip(), "%H:%M:%S")
    return t.hour * 3600 + t.minute * 60 + t.second


def pair(expected, actual, tolerance):
    """Maximize matches, then minimize total time difference."""
    expected = sorted(expected, key=lambda row: row["t"])
    actual = sorted(actual, key=lambda row: row["t"])
    table = [[(0, 0, ()) for _ in range(len(actual) + 1)] for _ in range(len(expected) + 1)]
    for i in range(len(expected) - 1, -1, -1):
        for j in range(len(actual) - 1, -1, -1):
            choices = [table[i+1][j], table[i][j+1]]
            delta = abs(expected[i]["t"] - actual[j]["t"])
            if delta <= tolerance:
                n, cost, pairs = table[i+1][j+1]
                choices.append((n+1, cost+delta, ((i, j),)+pairs))
            table[i][j] = max(choices, key=lambda item: (item[0], -item[1]))
    return expected, actual, table[0][0][2]


def evaluate(labels, predictions, windows, tolerance):
    for w in windows:
        w["start"], w["end"] = clock(w["mulai"]), clock(w["selesai"])
        if w["start"] > w["end"]:
            raise ValueError("Interval lewat tengah malam harus dipisah.")
    for i, a in enumerate(windows):
        for b in windows[i+1:]:
            if a["laga"] == b["laga"] and max(a["start"], b["start"]) <= min(a["end"], b["end"]):
                raise ValueError("Interval bertumpang tindih.")
    def inside(row):
        return any(row["laga"] == w["laga"] and w["start"] <= row["t"] <= w["end"] for w in windows)
    for row in labels:
        row["t"] = clock(row["waktu"])
        if row["sot"].strip() not in ("ya", "tidak", "tidak diketahui"):
            raise ValueError("SOT harus ya, tidak, atau tidak diketahui.")
        if not inside(row):
            raise ValueError("Label di luar interval yang diperiksa.")
    for row in predictions:
        row["t"] = clock(row["waktu"])
    predictions = [row for row in predictions if inside(row)]
    matches, missed, extra = [], [], []
    groups = {(r["laga"], r["tim"].strip().upper()) for r in labels + predictions}
    for game, team in sorted(groups):
        a = [r for r in labels if r["laga"] == game and r["tim"].strip().upper() == team]
        b = [r for r in predictions if r["laga"] == game and r["tim"].strip().upper() == team]
        a, b, pairs = pair(a, b, tolerance)
        ai, bi = {i for i, _ in pairs}, {j for _, j in pairs}
        matches.extend((a[i], b[j]) for i, j in pairs)
        missed.extend(row for i, row in enumerate(a) if i not in ai)
        extra.extend(row for i, row in enumerate(b) if i not in bi)
    return matches, missed, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("prediksi")
    parser.add_argument("interval")
    parser.add_argument("--toleransi", type=float, default=5)
    args = parser.parse_args()
    if args.toleransi < 0:
        parser.error("Toleransi harus >= 0")
    labels = read(args.label, ("laga", "waktu", "tim", "sot"))
    predictions = read(args.prediksi, ("laga", "waktu", "tim", "hasil"))
    windows = read(args.interval, ("laga", "mulai", "selesai"))
    if not windows:
        raise ValueError("Belum ada interval yang diperiksa.")
    matches, missed, extra = evaluate(labels, predictions, windows, args.toleransi)
    print(f"Shot cocok: {len(matches)} | terlewat: {len(missed)} | prediksi tambahan: {len(extra)}")
    correct = wrong = unknown = 0
    for label, prediction in matches:
        result = prediction["hasil"].strip().lower()
        predicted = "ya" if result in ("gol", "ditangkap", "ditepis") else "tidak" if result == "melenceng" else None
        truth = label["sot"].strip()
        if predicted is None or truth == "tidak diketahui":
            unknown += 1
        elif predicted == truth:
            correct += 1
        else:
            wrong += 1
    print(f"SOT untuk shot cocok: benar {correct} | berbeda {wrong} | belum jelas {unknown}")
    for title, rows in (("TERLEWAT", missed), ("TAMBAHAN", extra)):
        for row in rows:
            print(f"{title} | laga {row['laga']} | {row['waktu']} | {row['tim']}")


if __name__ == "__main__":
    main()
