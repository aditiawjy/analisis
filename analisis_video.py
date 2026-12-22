import argparse
import csv
import os
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from monitor_video import TempoTracker, estimate_camera_and_player_motion, motion_score, pitch_gray


FPS = 10
WIDTH, HEIGHT = 320, 180


def pitch_visible(rgb):
    height, width = rgb.shape[:2]
    sample = rgb[height // 5:height * 4 // 5:4, width // 10:width * 9 // 10:4]
    red, green, blue = sample.astype(np.int16).transpose(2, 0, 1)
    grass = (green > 45) & (green > red + 12) & (green > blue + 15)
    return grass.mean() >= 0.55


def frames(path):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror", "-nostdin",
        "-i", str(path), "-an", "-vf", f"fps={FPS},scale={WIDTH}:{HEIGHT}",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    size = WIDTH * HEIGHT * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        while data := decoder.stdout.read(size):
            if len(data) != size:
                raise ValueError("Frame tidak lengkap.")
            yield np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        if decoder.wait():
            raise ValueError("FFmpeg gagal membaca video.")


def intervals(source, seconds=5):
    previous = None
    count = visible = 0
    tracker = TempoTracker(seconds)
    start = 0
    for index, rgb in enumerate(source):
        count += 1
        if pitch_visible(rgb):
            visible += 1
            current, sx, sy = pitch_gray(rgb, is_rgb=True)
            if previous is not None:
                pan, _, motion, peak = estimate_camera_and_player_motion(previous, current, sx, sy)
                tracker.observe(motion_score(previous, current), pan, motion, peak, now=index / FPS)
            previous = current
        else:
            previous = None
        if count == seconds * FPS:
            yield summarize(start, count, visible, tracker)
            start += count / FPS
            count = visible = 0
            tracker = TempoTracker(seconds)
    if count:
        yield summarize(start, count, visible, tracker)


def summarize(start, count, visible, tracker):
    level, _, _, tempo, pan, _, cuts = tracker.summary()
    if visible < count * 0.8:
        level = "LAPANGAN TIDAK JELAS"
    valid = level in ("TINGGI", "SEDANG", "LAMBAT")
    return (start, start + count / FPS, round(100 * visible / count, 1),
            level or "SAMPEL KURANG", round(tempo, 1) if valid else "",
            round(pan, 1) if valid else "", cuts)


def analyze(path):
    output = path.with_suffix(".tempo.csv")
    rows = list(intervals(frames(path)))
    if not rows:
        raise ValueError("Video tidak berisi frame yang bisa dianalisis.")
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False,
                                     encoding="utf-8", newline="") as temp:
        writer = csv.writer(temp)
        writer.writerow(["mulai_detik", "akhir_detik", "lapangan_persen", "tempo_visual",
                         "indeks_tempo", "kamera_px_per_detik", "perubahan_adegan"])
        writer.writerows(rows)
    try:
        os.replace(temp.name, output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    print(f"{len(rows)} interval, {rows[-1][1]:.1f} detik. Laporan: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analisis tempo visual per lima detik.")
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    try:
        analyze(args.video)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Analisis gagal. {error}\n")
