import argparse
import csv
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import streamlink
from mss.screenshot import ScreenShot

from auto_record import LiveAnalysis, on_pitch
from detektor_yolo import Football
from evaluasi import Evaluation
from shot_panel import PanelReader


def monitor(args, deadline):
    streams = streamlink.streams(f"https://www.twitch.tv/{args.channel}")
    source = next((streams[k] for k in ("720p", "720p30", "best") if k in streams), None)
    if not source:
        print("Channel offline.", flush=True)
        return
    name = args.channel + datetime.now().strftime("_%Y%m%d_%H%M%S_%f")
    base = args.output_dir / name
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "quiet", "-n", "-re",
           "-rw_timeout", "15000000", "-i", source.url]
    if args.video:
        cmd += ["-map", "0:v:0", "-c:v", "copy", "-movflags", "+frag_keyframe+empty_moov",
                str(base.with_suffix(".mp4"))]
    cmd += ["-an", "-vf", "fps=5,scale=1280:720", "-pix_fmt", "bgra", "-f", "rawvideo", "pipe:1"]
    size = 1280 * 720 * 4
    try:
        model = Football()
    except Exception as exc:
        print(f"Estimasi tembakan video tidak tersedia: {exc}", flush=True)
        model = None
    with ThreadPoolExecutor(1) as ocr, ThreadPoolExecutor(1) as scans, subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        stop = threading.Event()
        last = time.monotonic()

        def watchdog():
            while not stop.wait(1):
                now = time.monotonic()
                if now >= deadline or now - last > 35:
                    if proc.poll() is None:
                        proc.terminate()
                    return

        watcher = threading.Thread(target=watchdog, daemon=True)
        watcher.start()
        try:
            panel = PanelReader()
            live = LiveAnalysis(base.with_suffix(".match1.live.csv"), ocr, args.channel,
                                yolo=model, football=model is not None)
            live.source_id = name + (".mp4" if args.video else "")
            live.on_report = Evaluation(base.with_suffix(".evaluasi.csv")).observe
            gap = False
            index = 0
            while time.monotonic() < deadline:
                raw = proc.stdout.read(size)
                if len(raw) != size:
                    break
                last = time.monotonic()
                frame = ScreenShot.from_size(bytearray(raw), 1280, 720)
                pitch = on_pitch(frame)
                if pitch:
                    number = live.board.number
                    live.analyze_frame(frame, index / 5, gap)
                    if live.board.number != number:
                        live.path = base.with_suffix(f".match{live.board.number}.live.csv")
                        live.last_report = -5
                    gap = False
                else:
                    gap = True
                updates = panel.poll(scans, live, frame, index / 5, pitch)
                for kind, pair in (updates or {}).items():
                    setattr(live, kind, pair)
                    if kind == "sot":
                        live.sot_source = "OCR"
                    label = "Total Shots" if kind == "official" else "Shots on Target"
                    print(f"[{index/5:.1f}s] {label} layar: {pair[0]}-{pair[1]}", flush=True)
                    with live.path.with_suffix(".panel.csv").open("a", newline="", encoding="utf-8") as out:
                        writer = csv.writer(out)
                        if not out.tell():
                            writer.writerow(["detik","statistik","home","away","sumber"])
                        writer.writerow([index/5,label,*pair,"OCR"])
                index += 1
        finally:
            stop.set()
            watcher.join()
            if proc.poll() is None:
                proc.terminate()


def main():
    parser = argparse.ArgumentParser(description="Pantau Twitch otomatis, statistik saja secara default.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--video", action="store_true", help="Simpan juga MP4 per koneksi.")
    parser.add_argument("--durasi", type=int, default=86400, help="Batas detik, default 24 jam.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "rekaman")
    args = parser.parse_args()
    match = re.fullmatch(r"(?:https?://)?(?:www\.)?twitch\.tv/(\w+)/?(?:[?#].*)?", args.url, re.ASCII)
    if not match or args.durasi < 1:
        parser.error("Gunakan URL channel Twitch dan durasi positif.")
    args.channel = match[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.durasi
    while time.monotonic() < deadline:
        try:
            monitor(args, deadline)
        except (streamlink.StreamlinkError, OSError) as error:
            print(f"Koneksi atau berkas gagal: {type(error).__name__}", flush=True)
        if time.monotonic() < deadline:
            print("Mencoba kembali dalam 20 detik...", flush=True)
            time.sleep(max(0, min(20, deadline - time.monotonic())))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Pemantauan dihentikan.")
