import argparse
import csv
import json
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import mss

from pilih_area_video import AREA_PATH


def load_area(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    area = {key: saved[key] for key in ("left", "top", "width", "height")}
    if any(type(value) is not int for value in area.values()):
        raise ValueError("Koordinat harus berupa bilangan bulat.")
    if area["width"] <= 0 or area["height"] <= 0:
        raise ValueError("Lebar dan tinggi harus positif.")
    return area


def build_ffmpeg_command(area, fps, video_path):
    return [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-n", "-f", "rawvideo", "-pixel_format", "bgra",
        "-video_size", f"{area['width']}x{area['height']}", "-framerate", str(fps),
        "-i", "pipe:0", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        "-g", str(fps * 2),
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-pix_fmt", "yuv420p", str(video_path),
    ]


def record(area, output_dir, fps, duration):
    output_dir.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("pertandingan_%Y%m%d_%H%M%S_%f")
    video_path = output_dir / f"{name}.mp4"
    times_path = output_dir / f"{name}.csv"
    command = build_ffmpeg_command(area, fps, video_path)

    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    handled_signals = [sig for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)) if sig is not None]
    previous_handlers = {sig: signal.getsignal(sig) for sig in handled_signals}
    for sig in handled_signals:
        signal.signal(sig, request_stop)

    try:
        with mss.MSS() as screen, times_path.open("x", newline="", encoding="utf-8") as times:
            timestamps = csv.writer(times)
            timestamps.writerow(["frame", "waktu_rekam", "detik_sejak_mulai"])
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            ) as encoder:
                start = time.perf_counter()
                frame_number = 0
                print("Perekaman berjalan. Tekan Ctrl+C untuk berhenti.", flush=True)
                try:
                    while not stop_requested and (duration is None or time.perf_counter() - start < duration):
                        captured_at = datetime.now().astimezone()
                        elapsed = time.perf_counter() - start
                        frame = screen.grab(area)
                        encoder.stdin.write(frame.bgra)
                        timestamps.writerow([frame_number, captured_at.isoformat(timespec="milliseconds"), f"{elapsed:.3f}"])
                        frame_number += 1
                        time.sleep(max(0, start + frame_number / fps - time.perf_counter()))
                except (KeyboardInterrupt, BrokenPipeError):
                    pass
                finally:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg gagal menyelesaikan rekaman.")
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    if frame_number == 0:
        raise RuntimeError("Tidak ada frame yang berhasil direkam.")
    return video_path, times_path, frame_number


def main():
    parser = argparse.ArgumentParser(description="Rekam area video dan waktu tangkap setiap frame.")
    parser.add_argument("--area", type=Path, default=AREA_PATH, help="File JSON koordinat area.")
    parser.add_argument("--output-dir", type=Path, default=AREA_PATH.parent / "rekaman")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--durasi", type=int, help="Batas rekam dalam detik. Default sampai Ctrl+C.")
    args = parser.parse_args()
    if args.fps < 1 or (args.durasi is not None and args.durasi < 1):
        parser.error("FPS dan durasi harus positif.")
    try:
        area = load_area(args.area)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Area belum tersedia atau tidak valid. Jalankan pilih_area_video.py. ({error})\n")
    try:
        video, times, frame_count = record(area, args.output_dir, args.fps, args.durasi)
    except (OSError, RuntimeError, mss.ScreenShotError) as error:
        parser.exit(1, f"Perekaman gagal. ({error})\n")
    print(f"{frame_count} frame disimpan.\nVideo: {video}\nCap waktu: {times}")


if __name__ == "__main__":
    main()
