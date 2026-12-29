import argparse
import csv
import json
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import imageio_ffmpeg
import mss

from pilih_area_video import AREA_PATH, enable_dpi_awareness
from window_capture import VideoSource, full_speed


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


class WindowPicture:
    """The match as its own window draws it. Nothing else on the screen gets into the recording."""
    def __init__(self, source):
        self.source = source
        self.size = None        # width, height; a video file cannot change its size
        self.last = None

    def ready(self):
        """Look for the window; True once it is found and its frame is settled."""
        self.source.follow()
        if self.source.target is None:
            # The search needs to see whether there is a pitch. This picture is not kept.
            try:
                self.source.grab(self.source.area)
            except mss.ScreenShotError:
                pass
            return False
        if not self.source.settled or self.grab() is None:
            return False
        return True

    def grab(self):
        """The newest picture, or the one before it while the window shows no match."""
        source = self.source
        if self.size is not None:
            self.ready_again()
        if source.target is not None and not source.desktop.minimized(source.target):
            image = source.cut(source.target, source.area, source.offset)
            if image is not None:
                source.last = image
                size = self.size or (image.shape[1], image.shape[0])
                self.last = image if (image.shape[1], image.shape[0]) == size else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return self.last

    def ready_again(self):
        """Follow a window that is moved, and find it again when it was lost."""
        self.source.follow()
        if self.source.target is None:
            try:
                self.source.grab(self.source.area)
            except mss.ScreenShotError:
                pass

    def start(self):
        self.size = self.last.shape[1], self.last.shape[0]
        return dict(width=self.size[0], height=self.size[1])


def wait_for_window(picture, now=time.monotonic, pause=time.sleep):
    print("Mencari jendela video. Pastikan lapangan pertandingan terlihat...", flush=True)
    begun, told = now(), False
    while not picture.ready():
        if not told and now() - begun > 25:
            told = True
            print("Belum ketemu. Putar pertandingannya, atau pilih ulang area dengan pilih_area_video.py.", flush=True)
        pause(.1)


def record(area, output_dir, fps, duration, picture=None):
    """picture: a WindowPicture that is ready, or None for everything on that part of the screen."""
    if picture:
        area = picture.start()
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
                        frame = picture.grab().tobytes() if picture else screen.grab(area).bgra
                        # A slow computer repeats a picture, or the recording would play too fast.
                        for _ in range(max(1, int(elapsed * fps) + 1 - frame_number)):
                            encoder.stdin.write(frame)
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
    parser.add_argument("--layar", action="store_true",
                        help="Rekam semua yang tampil di kotak layar itu, termasuk jendela lain di atasnya.")
    args = parser.parse_args()
    if args.fps < 1 or (args.durasi is not None and args.durasi < 1):
        parser.error("FPS dan durasi harus positif.")
    try:
        area = load_area(args.area)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Area belum tersedia atau tidak valid. Jalankan pilih_area_video.py. ({error})\n")
    enable_dpi_awareness()
    full_speed()
    try:
        with mss.MSS() as screen:
            picture = None if args.layar else WindowPicture(VideoSource(screen, area))
            if picture and picture.source.desktop is None:
                parser.exit(1, "Jendela video tidak bisa dibaca di komputer ini. Pakai --layar.\n")
            if picture:
                try:
                    wait_for_window(picture)
                except KeyboardInterrupt:
                    parser.exit(1, "Dibatalkan. Belum ada yang direkam.\n")
                print("Hanya jendela video yang direkam. Jendela lain boleh menutupinya, tapi jangan diperkecil.", flush=True)
            video, times, frame_count = record(area, args.output_dir, args.fps, args.durasi, picture)
    except (OSError, RuntimeError, mss.ScreenShotError) as error:
        parser.exit(1, f"Perekaman gagal. ({error})\n")
    print(f"{frame_count} frame disimpan.\nVideo: {video}\nCap waktu: {times}")


if __name__ == "__main__":
    main()
