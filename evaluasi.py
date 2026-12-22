import csv
from collections import deque


class Evaluation:
    """Compare a visual signal with later confirmed scoreboard changes."""

    def __init__(self, path):
        self.path = path
        self.samples = deque()
        self.last = None

    def observe(self, row):
        if row.get("tempo") == "TERPUTUS":
            self.samples.clear()
            self.last = None
            return
        if not row["menit"] or not row["skor"]:
            return
        minute, second = map(int, row["menit"].split(":"))
        now = 60 * minute + second
        score = tuple(map(int, row["skor"].split("-")))
        number = row["pertandingan"]
        if self.last:
            old_number, old_time, old_score, elapsed = self.last
            if (old_number != number or not 0 <= now - old_time <= 120
                    or row["detik_sejak_mulai"] - elapsed > 25
                    or any(a < b for a, b in zip(score, old_score))
                    or sum(score) - sum(old_score) > 1):
                self.samples.clear()
        self.last = number, now, score, row["detik_sejak_mulai"]
        while self.samples and self.samples[0][0] < now - 930:
            self.samples.popleft()
        results = []
        for start, sample, signal, pending in self.samples:
            for horizon in sorted(pending):
                lag = now - start - horizon * 60
                if lag < 0:
                    continue
                pending.remove(horizon)
                # Do not attribute a goal first seen after the deadline to this window.
                if lag > 60 or (lag and score != old_score):
                    continue
                goal = row["skor"] != sample["skor"]
                results.append([number, sample["menit"], row["menit"], horizon,
                                sample["skor"], row["skor"], sample["indeks_tempo"],
                                sample["tekanan_detik"], sample["momentum"],
                                int(signal), int(goal), int(signal == goal),
                                "gambar" if sample.get("pola_visual", "").startswith("Tanpa radar |") else "radar"])
        valid = row["radar_valid_detik"]
        visual = row.get("pola_visual", "")
        if visual.startswith("Tanpa radar |") and "Kandidat bola" in visual:
            if not self.samples or now > self.samples[-1][0]:
                self.samples.append((now, row, "Aktivitas dekat dugaan gawang" in visual, {5, 10, 15}))
        elif (valid >= 20 and row["tekanan_detik"] != "" and row["indeks_tempo"] != ""
                and (not self.samples or now > self.samples[-1][0])):
            signal = (row["tekanan_detik"] >= valid * .6 and
                      row["masuk_kotak_kiri"] + row["masuk_kotak_kanan"] >= 2)
            self.samples.append((now, row, signal, {5, 10, 15}))
        if results:
            with self.path.open("a", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                if out.tell() == 0:
                    writer.writerow(["pertandingan", "awal", "akhir", "horizon_menit", "skor_awal",
                                     "skor_akhir", "tempo", "tekanan_detik", "momentum",
                                     "sinyal_tekanan", "gol_terdeteksi", "sesuai", "sumber"])
                writer.writerows(results)


def audit_history(folder):
    """Count usable observations without inventing labels for older recordings."""
    from collections import Counter
    totals = Counter()
    for path in folder.glob("*.live.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                totals["laporan"] += 1
                if row.get("tempo") == "TERPUTUS":
                    totals["terputus"] += 1
                elif row.get("pola_visual", "").startswith("Tanpa radar |"):
                    totals["tanpa radar"] += 1
                    if "Kandidat bola" in row["pola_visual"]:
                        totals["kandidat bola"] += 1
                elif row.get("zona_bola"):
                    totals["radar dengan bola"] += 1
                else:
                    totals["tanpa posisi atau mode lama"] += 1
    return totals


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("rekaman"))
    counts = audit_history(parser.parse_args().folder)
    print(dict(counts))
    if not counts["tanpa radar"]:
        print("Belum ada laporan mode tanpa radar untuk evaluasi.")
