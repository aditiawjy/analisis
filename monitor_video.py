import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from math import ceil
from pathlib import Path
from tkinter import messagebox, simpledialog
from urllib.parse import urlsplit

import imageio_ffmpeg
import mss
import numpy as np
from dashboard import BallOverlay, StableLabel, draw_ball, show_frame
from match_patterns import ANALYSIS_INTERVAL, MatchPatterns, minute_summary
from five_points import points_text
from situasi import openness_text, plain
import rekap
import ringkasan
from chance_tracker import GoalWatch, goal_text
from weak_spots import signal_text
from support import support_text
from goal_chance import another_goal, by_side, minute_of, prediction_text, stalled, stalled_text, fading, fading_text, goalless, goalless_text, late_signs, late_text, team_chances
from player_signals import signals_list, signals_text
from jejak import ENDING as TRAIL, Trail
from big_chances import big_chance_stats
from signal_log import FIELDS as SIGNAL_FIELDS, PASS_FIELDS, SHOT_FIELDS, PassWatch, ShotWatch, SignalWatch
from attack_grade import quality_text
from match_memory import MatchMemory
from official_stats import OfficialStats, fields as official_fields
from pace import Pace, pace_text
from scoreboard_reader import TEAM_CODES, BoardReader, LayoutFinder, board_crops, kit_reading, load_profile, mended, misread

from window_capture import VideoSource, full_speed
from pilih_area_video import AREA_PATH, SCOREBOARD_PATHS, STAT_PATHS, enable_dpi_awareness


DEBUG_ANALYSIS = False


def debug_print(*args,**kwargs):
    if DEBUG_ANALYSIS:
        print(*args,**kwargs)


def load_area(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    area = {key: saved[key] for key in ("left", "top", "width", "height")}
    if any(type(value) is not int for value in area.values()):
        raise ValueError("Koordinat harus berupa bilangan bulat.")
    if area["width"] <= 0 or area["height"] <= 0:
        raise ValueError("Lebar dan tinggi area harus positif.")
    return area


def read_count(tesseract, pixels):
    gray = np.max(pixels[:, :, :3], axis=2)
    if gray.max() - gray.min() < 20:
        return None
    scale = max(1, 60 // gray.shape[0])
    gray = gray.repeat(scale, axis=0).repeat(scale, axis=1)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if np.median(border) < (int(gray.max()) + int(gray.min())) / 2:
        gray = 255 - gray
    cutoff = (int(gray.max()) + int(gray.min())) // 2
    ink = np.where(gray <= cutoff)
    gray = gray[ink[0].min():ink[0].max() + 1, ink[1].min():ink[1].max() + 1]
    gray = np.where(gray <= cutoff, 0, 255).astype(np.uint8)
    gray = np.pad(gray, 12, constant_values=255)
    height, width = gray.shape
    pgm = f"P5\n{width} {height}\n255\n".encode() + gray.tobytes()
    result = subprocess.run(
        [tesseract, "stdin", "stdout", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789", "tsv"],
        input=pgm,
        capture_output=True,
        timeout=3,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    words = [row for row in csv.DictReader(result.stdout.decode().splitlines(), delimiter="\t") if row["text"]]
    if len(words) == 1:
        word = words[0]
        if word["text"].isdigit() and len(word["text"]) <= 2 and float(word["conf"]) >= 60:
            return int(word["text"])
    return None


class ShotCounts:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.candidate = None
        self.repeats = 0
        self.updated_at = ""

    def observe(self, counts):
        if None in counts:
            self.candidate = None
            self.repeats = 0
            return False
        is_decrease = self.last is not None and any(value < last for value, last in zip(counts, self.last))
        required_repeats = 5 if is_decrease else 3
        if counts != self.candidate:
            self.candidate = counts
            self.repeats = 0
        self.repeats += 1
        if self.repeats < required_repeats:
            return False
        self.last = counts
        self.updated_at = time.strftime("%H:%M:%S")
        return True


class NextPicture:
    """Holds back the newest picture while the one before it is worked out.

    The search for players and ball in the new one runs in the meantime, so
    more pictures are read. Every picture keeps the moment it was taken.
    """
    def __init__(self):
        self.held = None

    def clear(self):
        self.held = None

    def swap(self,rgb,taken,tracker,busy=True):
        """(picture, moment, what was started for it) of the picture before, or None."""
        before,self.held = self.held,(rgb,taken,tracker.prepare(rgb) if busy else None)
        if before is not None and before[0].shape!=rgb.shape:
            return None
        return before


class LiveCadence:
    """Schedule capture starts on the same clock, including grab and render time."""
    def __init__(self):
        self.deadline = None
        self.interval = ANALYSIS_INTERVAL

    def delay(self, started, finished, interval=ANALYSIS_INTERVAL):
        if self.deadline is None or interval!=self.interval or abs(started-self.deadline)>=interval:
            self.deadline = started
        self.interval = interval
        self.deadline += interval
        # Recover normal capture jitter gradually. Never replay missed frames.
        target = max(started+.65*interval,self.deadline)
        return max(1,round(1000*(target-finished)))


def blurred_gray(screenshot, is_rgb=False):
    pixels = np.asarray(screenshot)
    if is_rgb:
        w0, w1, w2 = 77, 150, 29
    else:
        w0, w1, w2 = 29, 150, 77
    gray = (
        w0 * pixels[:, :, 0].astype(np.uint16)
        + w1 * pixels[:, :, 1].astype(np.uint16)
        + w2 * pixels[:, :, 2].astype(np.uint16)
    ) >> 8
    # Rata-rata lokal 21 × 21 tanpa mengubah ukuran frame.
    import cv2
    sums = cv2.boxFilter(gray.astype(np.uint8),cv2.CV_32S,(21,21),
                         normalize=False,borderType=cv2.BORDER_REPLICATE)
    return (sums // 441).astype(np.int16)


def motion_score(previous, current):
    return 100 * np.count_nonzero(np.abs(current - previous) > 25) / current.size


def motion_status(score):
    if score > 18.0:
        return "Perubahan visual besar", "#a81818"
    if score > 6.5:
        return "Gerakan tinggi", "#825500"
    return "Gerakan rendah", "#146b31"


def pitch_gray(frame, is_rgb=False):
    pixels = np.asarray(frame)
    height, width = pixels.shape[:2]
    y1, y2 = int(height * 0.14), int(height * 0.86)
    x1, x2 = int(width * 0.10), int(width * 0.90)
    crop = pixels[y1:y2, x1:x2]
    step_y = max(1, crop.shape[0] // 128)
    step_x = max(1, crop.shape[1] // 256)
    sub = crop[::step_y, ::step_x]
    if is_rgb:
        w0, w1, w2 = 0.299, 0.587, 0.114
    else:
        w0, w1, w2 = 0.114, 0.587, 0.299
    gray = (
        w0 * sub[:, :, 0].astype(np.float32)
        + w1 * sub[:, :, 1].astype(np.float32)
        + w2 * sub[:, :, 2].astype(np.float32)
    )
    scale_x = (640.0 / max(1, width)) * step_x
    scale_y = (360.0 / max(1, height)) * step_y
    return gray, scale_x, scale_y


def estimate_camera_and_player_motion(prev_pitch, curr_pitch, scale_x, scale_y):
    a = prev_pitch - prev_pitch.mean()
    b = curr_pitch - curr_pitch.mean()
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cross = fa * np.conj(fb)
    denom = np.abs(cross)
    cross = cross / np.where(denom > 1e-9, denom, 1.0)
    corr = np.fft.irfft2(cross, s=a.shape)
    peak_y, peak_x = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[peak_y, peak_x])
    dy = int(peak_y - a.shape[0] if peak_y > a.shape[0] // 2 else peak_y)
    dx = int(peak_x - a.shape[1] if peak_x > a.shape[1] // 2 else peak_x)
    # FFT peak maps current to previous. Compare only overlapping pixels.
    height, width = a.shape
    y, x = max(0, dy), max(0, dx)
    h, w = height - abs(dy), width - abs(dx)
    ref = prev_pitch[y:y+h, x:x+w]
    moving = curr_pitch[y-dy:y-dy+h, x-dx:x-dx+w]
    player_motion = float(np.mean(np.abs(moving - ref) > 15.0)) * 100.0
    pan_dx = float(dx * scale_x)
    pan_px = float(np.hypot(pan_dx, dy * scale_y))
    return pan_px, pan_dx, player_motion, peak


class TempoTracker:
    def __init__(self, window_sec=30.0):
        self.window_sec = window_sec
        self._samples = deque()
        self._interval_samples = deque()
        self._prev_cut = False
        self._prev_time = None
        self.last_level = None

    def observe(self, score, pan_px=0.0, player_motion=0.0, peak=1.0, now=None, pause=""):
        now = time.monotonic() if now is None else now
        dt = max(0.02, now - self._prev_time) if self._prev_time is not None else 0.1
        self._prev_time = now
        is_cut = score > 18.0 or peak < 0.08
        is_new_cut = is_cut and not self._prev_cut
        self._prev_cut = is_cut
        pan_speed = 0.0 if is_cut else min(250.0, pan_px / dt)
        self._samples.append((now, pan_speed, player_motion, is_cut or bool(pause), is_new_cut))
        self._interval_samples.append(self._samples[-1])
        while self._interval_samples[0][0] < now-60:
            self._interval_samples.popleft()
        cutoff = now - self.window_sec
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if pause:
            return None, f"Tempo: Jeda - {pause}", "#555555", 0., 0., 0., 0
        return self.summary()

    def interval(self,end,evidence=None):
        rows = [r for r in self._interval_samples if end-15<r[0]<=end]
        normal = [r for r in rows if not r[3]]
        visual = len(normal)>=5 and normal[-1][0]-normal[0][0]>=2
        if visual:
            level,_,_,index,pan,_,_ = self.summary(rows)
        else:
            level,index = "BELUM TERUKUR",""
        if evidence is not None:
            turns = evidence["pergantian"]
            parts = [(30,evidence["laju_pemain"]),(25,evidence["progres_bola"]),
                     (20,min(100,turns*50) if turns!="" else ""),
                     (15,evidence["gerak_formasi"])]
            active = [(weight,value) for weight,value in parts if value!=""]
            # Switches alone cannot measure speed. Keep the visual fallback labelled.
            if any(value!="" for weight,value in parts if weight!=20):
                if visual:
                    active.append((10,min(100,pan*2.5)))
                index = sum(w*v for w,v in active)/sum(w for w,_ in active)
                evidence["jenis_tempo"] = "Permainan"
                level = "TINGGI" if index>=60 else "SEDANG" if index>=30 else "LAMBAT"
        return level,round(index,1) if index!="" else ""

    def summary(self,rows=None):
        samples = self._samples if rows is None else rows
        if not samples:
            return None, "Tempo: Menghitung...", "#555555", 0.0, 0.0, 0.0, 0
        span = samples[-1][0] - samples[0][0]
        cuts = sum(1 for _, _, _, _, new_cut in samples if new_cut)
        normal = [(pan, player) for _, pan, player, is_cut, _ in samples if not is_cut]
        if rows is None and span < min(5.0, self.window_sec / 2) and len(samples) < 15:
            return (
                None,
                f"Tempo: Menghitung ({int(span)}/{int(self.window_sec)}d)...",
                "#555555",
                0.0,
                0.0,
                0.0,
                cuts,
            )
        if not normal:
            return (
                "TERPUTUS",
                f"Tempo: TERPUTUS / REPLAY | Cut: {cuts}x",
                "#555555",
                0.0,
                0.0,
                0.0,
                cuts,
            )
        avg_pan = sum(pan for pan, _ in normal) / len(normal)
        avg_player = sum(player for _, player in normal) / len(normal)
        pan_score = min(100.0, (avg_pan / 40.0) * 100.0)
        player_score = min(100.0, (avg_player / 8.0) * 100.0)
        tempo_index = 0.10 * pan_score + 0.90 * player_score
        if tempo_index >= 60.0:
            level, color = "TINGGI", "#a81818"
        elif tempo_index >= 30.0:
            level, color = "SEDANG", "#825500"
        else:
            level, color = "LAMBAT", "#146b31"
        text = (
            f"Tempo visual: {level} ({tempo_index:.0f}/100)  |  "
            f"Kamera: {avg_pan:.0f} px/d  |  Pemain: {avg_player:.1f}%  |  Cut: {cuts}x"
        )
        return level, text, color, tempo_index, avg_pan, avg_player, cuts


class MatchAnalyzer:
    def __init__(self, window_sec=120.0):
        self.window_sec = window_sec
        self._samples = deque()
        self._attacks = deque()
        self._reversals = deque()
        self._cuts = deque()
        self._replays = deque()
        self._prev_time = None
        self._prev_cut = False
        self._last_dir = 0
        self._last_attack_t = -999.0
        self._last_reversal_t = -999.0
        self._last_replay_t = -999.0
        self.last_pattern = None

    def observe(self, score, pan_px=0.0, pan_dx=0.0, player_motion=0.0, peak=1.0, now=None, pause=""):
        now = time.monotonic() if now is None else now
        dt = max(0.02, now - self._prev_time) if self._prev_time is not None else 0.2
        self._prev_time = now
        is_cut = score > 18.0 or peak < 0.08
        is_new_cut = is_cut and not self._prev_cut
        self._prev_cut = is_cut
        if pause:
            is_cut = True
            self._last_dir = 0
        pan_speed = 0.0 if is_cut else min(250.0, pan_px / dt)
        dx_speed = 0.0 if is_cut else max(-250.0, min(250.0, pan_dx / dt))
        is_stall = (not is_cut) and pan_speed < 5.0 and player_motion < 4.5
        self._samples.append((now, is_cut, is_stall))

        if (not is_cut) and pan_speed >= 35.0 and (now - self._last_attack_t) >= 2.5:
            self._attacks.append(now)
            self._last_attack_t = now

        if (not is_cut) and abs(dx_speed) >= 15.0:
            direction = 1 if dx_speed > 0 else -1
            if self._last_dir != 0 and direction != self._last_dir and (now - self._last_reversal_t) >= 1.5:
                self._reversals.append(now)
                self._last_reversal_t = now
            self._last_dir = direction

        if is_new_cut:
            self._cuts.append(now)
        if pause=="Dugaan replay" and now-self._last_replay_t>=5:
            self._replays.append(now)
            self._last_replay_t = now

        cutoff = now - self.window_sec
        for bucket in (self._attacks, self._reversals, self._cuts, self._replays):
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        return self.summary()

    def summary(self, score_tracker=None, now=None):
        if not self._samples:
            return None, "Pola: Mengumpulkan data...", "#555555", 0.0, 0.0, 0.0, 0
        span = self._samples[-1][0] - self._samples[0][0]
        if span < min(15.0, self.window_sec / 2):
            return (
                None,
                f"Pola: Mengumpulkan data ({int(span)}/15d)...",
                "#555555",
                0.0,
                0.0,
                0.0,
                len(self._replays),
            )
        minutes = max(span / 60.0, 0.25)
        attacks_pm = len(self._attacks) / minutes
        reversals_pm = len(self._reversals) / minutes
        cuts_pm = len(self._cuts) / minutes
        replays = len(self._replays)
        normal_samples = [stall for _, is_cut, stall in self._samples if not is_cut]
        stall_ratio = (100.0 * sum(1 for s in normal_samples if s) / len(normal_samples)) if normal_samples else 100.0

        if attacks_pm >= 3.0 or (reversals_pm >= 4.0 and stall_ratio < 35.0) or (replays >= 1 and attacks_pm >= 1.5):
            pattern, color = "KAMERA AKTIF", "#146b31"
        elif stall_ratio >= 45.0 or (cuts_pm >= 4.0 and attacks_pm < 1.5):
            pattern, color = "BANYAK JEDA", "#6b21a8"
        else:
            pattern, color = "KAMERA STABIL", "#146b31"

        win_label = f"{int(self.window_sec // 60)}m" if self.window_sec >= 60 else f"{int(self.window_sec)}d"
        text = (
            f"Pola {win_label}: {pattern}  |  Pan: {attacks_pm:.1f}/m  |  "
            f"Balik arah: {reversals_pm:.1f}/m  |  Diam: {stall_ratio:.0f}%  |  Replay: {replays}x"
        )
        return pattern, text, color, attacks_pm, reversals_pm, stall_ratio, replays


_ocr_warned = {}


def warn_ocr(label, error, now=None):
    """Laporkan kegagalan OCR, paling sering sekali per 30 detik untuk tiap jenis."""
    now = time.monotonic() if now is None else now
    key = label, type(error).__name__
    if now - _ocr_warned.get(key, float("-inf")) >= 30:
        _ocr_warned[key] = now
        print(f"OCR {label} gagal: {type(error).__name__}: {error}", flush=True)


def find_tesseract():
    tesseract = shutil.which("tesseract")
    if tesseract:
        return tesseract
    candidates = [Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe"]
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
    return next((str(path) for path in candidates if path.is_file()), None)


def resize_linear(gray, scale):
    h, w = gray.shape
    ys = np.clip((np.arange(h * scale) + 0.5) / scale - 0.5, 0, h - 1)
    xs = np.clip((np.arange(w * scale) + 0.5) / scale - 0.5, 0, w - 1)
    y0, x0 = ys.astype(int), xs.astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    top = gray[y0][:, x0] * (1 - fx) + gray[y0][:, x1] * fx
    bottom = gray[y1][:, x0] * (1 - fx) + gray[y1][:, x1] * fx
    return top * (1 - fy) + bottom * fy


def otsu_threshold(gray):
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    weight = np.cumsum(hist / hist.sum())
    mean = np.cumsum(hist / hist.sum() * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean[-1] * weight - mean) ** 2 / (weight * (1 - weight))
    return int(np.nanargmax(between))


def _ocr_crop(tesseract, crop_gray, whitelist):
    g = crop_gray.astype(np.float32)
    lo, hi = float(g.min()), float(g.max())
    if hi - lo < 20.0:
        return ""
    g = (g - lo) * (255.0 / (hi - lo))
    g = resize_linear(g, max(1, -(-64 // g.shape[0])))
    cutoff = otsu_threshold(g)
    border = np.concatenate((g[0], g[-1], g[:, 0], g[:, -1]))
    ink = g <= cutoff if np.median(border) > cutoff else g > cutoff
    rows, cols = np.where(ink)
    if rows.size == 0:
        return ""
    g = np.where(ink, 0, 255).astype(np.uint8)[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    g = np.pad(g, 16, constant_values=255)
    h, w = g.shape
    pgm = f"P5\n{w} {h}\n255\n".encode() + g.tobytes()
    result = subprocess.run(
        [tesseract, "stdin", "stdout", "--psm", "7", "-c", f"tessedit_char_whitelist={whitelist}"],
        input=pgm,
        capture_output=True,
        timeout=3,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.stdout.decode(errors="ignore").strip()


def parse_area_fraction(text):
    values = tuple(float(item) for item in text.split(","))
    if len(values) != 4 or not (0.0 <= values[0] < values[2] <= 1.0 and 0.0 <= values[1] < values[3] <= 1.0):
        raise argparse.ArgumentTypeError("Format area: x1,y1,x2,y2 (pecahan 0-1, x1<x2, y1<y2).")
    return values


def save_debug_crop(debug_dir, name, crop_rgb, text):
    stamp = time.strftime("%H%M%S")
    h, w = crop_rgb.shape[:2]
    pixels = np.ascontiguousarray(crop_rgb[:, :, :3], dtype=np.uint8)
    (debug_dir / f"{stamp}_{name}.ppm").write_bytes(f"P6\n{w} {h}\n255\n".encode() + pixels.tobytes())
    with (debug_dir / "ocr.txt").open("a", encoding="utf-8") as log:
        log.write(f"{stamp}\t{name}\t{text!r}\n")


def read_clock(tesseract, clock_rgb, debug_dir=None):
    clock = None
    clock_text = _ocr_crop(tesseract, luminance(clock_rgb), "0123456789:")
    match = re.fullmatch(r"(\d{1,3})\s*:?\s*(\d{2})", clock_text)
    if match and int(match.group(1)) <= 130 and int(match.group(2)) < 60:
        clock = f"{int(match.group(1)):02d}:{match.group(2)}"
    if debug_dir is not None:
        save_debug_crop(debug_dir, "menit", clock_rgb, clock_text)
    return clock


def parse_score(text):
    match = re.fullmatch(r"(\d{1,2})-(\d{1,2})", text.strip())
    if not match:
        raise argparse.ArgumentTypeError("Format skor: HOME-AWAY, mis. 0-0 atau 2-1.")
    return int(match.group(1)), int(match.group(2))


def luminance(rgb):
    pixels = rgb[:, :, :3].astype(np.float32)
    return 0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]


def score_halves(gray):
    h, w = gray.shape
    if h > w:
        return gray[:h // 2], gray[h - h // 2:]
    return gray[:, :w // 2], gray[:, w - w // 2:]


def changed_fraction(a, b):
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)) > 80))


class ScoreChangeDetector:
    CHANGED = 0.08
    SAME = 0.04

    def __init__(self, start=(0, 0), hold_sec=4.0, rebase_sec=30.0):
        self.start = start
        self.hold_sec = hold_sec
        self.rebase_sec = rebase_sec
        self.reset()

    def reset(self, start=None):
        self.start = self.start if start is None else start
        self.score = self.start
        self.last_diffs = None
        self._refs = None
        self._previous = None
        self._stable_since = None
        self._pending = None
        self._both_since = None
        self._drift_since = None

    @property
    def ready(self):
        return self._refs is not None

    def observe(self, gray, now=None):
        now = time.monotonic() if now is None else now
        halves = [np.clip(half, 0, 255).astype(np.uint8) for half in score_halves(gray)]
        if self._refs is None:
            if self._previous is None or max(map(changed_fraction, halves, self._previous)) > self.SAME:
                self._stable_since = now
            self._previous = halves
            if now - self._stable_since >= self.hold_sec:
                self._refs = halves
            return None
        diffs = [changed_fraction(half, ref) for half, ref in zip(halves, self._refs)]
        self.last_diffs = diffs
        changed = [diff > self.CHANGED for diff in diffs]
        same = [diff < self.SAME for diff in diffs]
        steady = max(map(changed_fraction, halves, self._previous)) <= self.SAME
        self._previous = halves
        # Pergeseran kecil yang menetap (noise, latar) akan menghalangi gol
        # berikutnya, jadi serap ke acuan selama tidak ada angka yang berubah.
        if any(changed) or all(same) or not steady:
            self._drift_since = None
        elif self._drift_since is None:
            self._drift_since = now
        elif now - self._drift_since >= self.hold_sec:
            self._refs = halves
            self._drift_since = self._pending = None
            return None
        if changed.count(True) == 1 and same.count(True) == 1:
            self._both_since = None
            team = changed.index(True)
            pending = self._pending
            if pending is None or pending[0] != team or changed_fraction(halves[team], pending[2]) > self.SAME:
                self._pending = (team, now, halves[team])
            elif now - pending[1] >= self.hold_sec:
                self._refs[team] = halves[team]
                self._pending = None
                self.score = tuple(value + (index == team) for index, value in enumerate(self.score))
                return team
            return None
        self._pending = None
        if all(changed):
            self._both_since = now if self._both_since is None else self._both_since
            if now - self._both_since >= self.rebase_sec:
                self._refs = self._previous = self._both_since = None
                print(f"{time.strftime('%H:%M:%S')} - Area skor berubah total > {self.rebase_sec:.0f}d; acuan diambil ulang.", flush=True)
        else:
            self._both_since = None
        return None


def clock_jumped(old,new,elapsed):
    """The clock cannot belong to the same match. Each half restarts its clock."""
    if old is None or new is None:
        return False
    if new>old+max(0,elapsed)*20+180:
        return True
    restart = any(edge<=new<=edge+180 and old>=edge for edge in (2700,5400,6300))
    return new<old-60 and not restart


class ScoreTracker:
    # Clock ranges in which the ends are certain, away from added time and the break.
    HALVES = ((60,44*60,1),(52*60,95*60,-1))
    SURE = 15       # seconds of agreement before a colour gets its name
    HINTED = 5      # enough when pale colours on the board say the same
    MOST = 60       # later evidence must still be able to correct the first
    GOAL = 12       # a goal weighs as much as this many seconds

    def __init__(self):
        self.official = OfficialStats()     # in the order of these names; only another match ends it
        self.known_players = {}             # who played for which team in earlier matches
        self.recap = None                   # folder it is read from again for every match
        self._recap_for = None
        self.reset()

    def release(self):
        """Forget the board, but remember which match it showed."""
        kept = (self.names,self.score,self._clock_seconds,self.clock_seen,self.names_seen,self.manual_names,self.sides)
        kept = kept if any(self.names) or not self._released else self._released
        self.reset()
        self._released = kept

    def after_release(self,names,total,now):
        """Whether the first board since the release shows another match."""
        old,score,seconds,seen,names_seen,manual,sides = self._released
        jumped = clock_jumped(seconds,total,now-(seen if seen is not None else now))
        same = set(old)&set(names)
        if jumped if not all(old) or len(same)==1 else not same:
            self._leave(names_seen if names_seen is not None else seen)
            return True
        self._released = None
        if all(old) and same:
            self.score,self.manual_names,self.sides = score,manual,sides
        return False

    def _leave(self,seen):
        self.reset()
        self.official.leave(seen)
        self.left_at = seen

    def check_official(self,patterns):
        """Leave out a panel of the game that contradicts the shots that were seen."""
        order = self.team_order(patterns)
        return self.official.refute([(t,"ab".index(k) if order==1 else 1-"ab".index(k)) for t,k,_ in patterns.shots.done]) if order else []

    def official_said(self):
        """The game's own numbers, without those that may belong to another match already on screen."""
        return self.official.known(self._released[4] if self._released and not any(self.names) else self.names_seen)

    def other_match(self,names,total,now):
        """Both names stay different from this match."""
        old = set(self.names)
        known = set(names)<=TEAM_CODES
        if (len(old)<2 or set(names)==old or
                not known and (old&set(names) or not all(re.fullmatch("[A-Z]{3}",n) for n in names))):
            self._other = None
            return False
        jumped = clock_jumped(self._clock_seconds,total,now-(self.clock_seen if self.clock_seen is not None else now))
        shared = old&set(names)
        fresh = names,now,now,0,0,None
        _,first,last,count,jumps,_ = self._other if self._other and self._other[0]==names else fresh
        if now-last>12:
            first,count,jumps = now,0,0
        count,jumps = count+1,jumps+jumped
        self._other = names,first,now,count,jumps,total
        if shared or not known:
            # A name may be a misreading, so the clock has to agree twice.
            return jumps>=2
        rested = self._last_transition is not None and now-self._last_transition<30
        return count>=2 and (rested or jumps>=2) or count>=3 and now-first>=4

    def reset(self):
        self.names = ("","")
        self.manual_names = ("","")
        self.names_seen = None
        self.left_at = None     # when the previous match was last on screen
        self._released = None
        self._other = None
        self.clock_seen = None
        self.score = None
        self.clock = None
        self._clock_seconds = None
        self._clock_chain = []
        self._chain_time = None
        self._clock_direct = self._clock_repairs = 0
        self._kit_votes = deque(maxlen=3)
        self._pale_votes = deque(maxlen=3)
        self.auto_mapping = {}
        self.pale_pair = ()     # like auto_mapping, from strips too pale to trust alone
        self.sides = {}         # (first colour, second colour): seconds of evidence
        self._sides_at = None
        self._waiting = [None,0.,0.,0]      # pair, seconds, when and at which clock it was last added to
        self._players_at = float("-inf")
        self.told_by_players = ()           # colour of the team named first and of the other one
        self.rates = deque(maxlen=4)
        self.paces = deque(maxlen=60)       # the same over the last minutes
        self.ticks = deque(maxlen=8)        # when it was read, and seconds of the match
        self.estimated = None
        self._next_match = None
        self._switch_candidate = None
        self._last_transition = None
        self._candidate = None
        self._candidate_at = None
        self._repeats = 0
        self._goals = deque()
        self.last_goal_at = None
        self.started_at = time.monotonic()

    def observe_clock(self, clock, now=None):
        if clock is None:
            return
        now = time.monotonic() if now is None else now
        minutes, seconds = clock.split(":")
        total = int(minutes) * 60 + int(seconds)
        # A consistent sequence may recover from a clipped initial digit,
        # but a single large jump cannot replace a recent clock.
        def limit(elapsed,known=True):
            speed = 12.
            if known and len(self.rates)>=2:
                # It crawls in replays and then runs on at its usual pace.
                speed = max(float(np.median(self.rates)),float(np.percentile(self.paces,90)))
            return min(180,max(15,elapsed*min(20,speed*1.8)+6))
        # An 8 on a small board can read as a 3 for half a minute. The other
        # digits still continue the clock, so take the tens from there. Not
        # forever: the earlier readings may have been the wrong ones.
        repaired = False
        if (self.clock_seen is not None and total>=600 and 0<=now-self.clock_seen<=60
                and self._clock_repairs<min(20,self._clock_direct)):
            fixed = self._clock_seconds+(total-self._clock_seconds)%600
            if fixed!=total and fixed-self._clock_seconds<=limit(now-self.clock_seen):
                total,clock = fixed,f"{fixed//60:02d}:{fixed%60:02d}"
                self._clock_repairs += 1
                repaired = True
        if (self._clock_chain and 0<=now-self._chain_time<=12
                and 0<=total-self._clock_chain[-1]<=limit(now-self._chain_time,False)):
            self._clock_chain.append(total)
        else:
            self._clock_chain = [total]
        self._chain_time = now
        trusted = self.clock_seen is not None and 0<=total-self._clock_seconds<=limit(now-self.clock_seen)
        required = 2 if self.clock_seen is None else 3
        progressing = len(self._clock_chain)>=required and total>self._clock_chain[0]
        if trusted or (progressing and (self.clock_seen is None or now-self.clock_seen>8)):
            if self.clock_seen is not None:
                elapsed = now-self.clock_seen
                rate = (total-self._clock_seconds)/elapsed if elapsed>0 else 0
                if .4<=rate<=20 and 1<=elapsed<=8:
                    self.rates.append(rate)
                    self.paces.append(rate)
                else:
                    self.rates.clear()
            if not repaired:
                self._clock_direct = self._clock_direct+1 if trusted else 1
                self._clock_repairs = 0
            if not trusted:
                self.ticks.clear()
            self.ticks.append((now,total))
            self.clock, self._clock_seconds = clock, total
            self.clock_seen = now
            self.estimated = None
            self._clock_chain = [total]

    def observe_kits(self,teams,order,clear=True):
        if not all(self.names):
            self._kit_votes.clear()
            self._pale_votes.clear()
        if not order or not all(self.names):
            # An unreadable strip is no evidence against the earlier ones.
            return
        pair = tuple(teams[::order])
        votes = self._kit_votes if clear else self._pale_votes
        votes.append(pair)
        if len(votes)==3 and len(set(votes))==1:
            if clear:
                self.auto_mapping = dict(zip(pair,(0,1)))
            else:
                self.pale_pair = pair

    def observe_sides(self,patterns,now):
        """The team named first attacks to the right before the break, then to the left.

        This held in every EA FC and eFootball match checked. With the clock and
        a settled direction it tells which colour belongs to which name.
        """
        before,self._sides_at = self._sides_at,now
        tracker,mode = patterns.tracker,patterns.tracker.orientation
        if (before is None or not 0<now-before<=5 or patterns.paused or not all(self.names)
                or len(tracker.teams)!=2 or not self.clock or now-self.clock_seen>5
                or mode.conflict or not (mode.manual or mode.settled)):
            return
        way = next((way for start,end,way in self.HALVES if start<=self._clock_seconds<=end),None)
        self._after_break(way,tuple(tracker.teams[::-tracker.direction]),now,min(2,now-before))
        if way:
            self._add_side(tuple(tracker.teams[::way*tracker.direction]),min(2,now-before))

    def _after_break(self,way,pair,now,weight):
        """EVE - MUN, 31 December 2026: opened at 46:00, which is added time or the second half.

        What was seen counts once the clock shows, without a break, that it was the second half.
        """
        held,seconds,at,clock = self._waiting
        broken = held!=pair or now-at>20 or self._clock_seconds<clock
        if way==1 or self.sides:
            self._waiting = [None,0.,0.,0]
        elif way is None and 2700<=self._clock_seconds<=52*60:
            self._waiting = [pair,weight+(0. if broken else seconds),now,self._clock_seconds]
        elif way==-1 and not broken:
            self._add_side(pair,seconds)

    def observe_players(self,form,teams,now):
        """Maguire and Rashford played for MUN before, so their colour is that of MUN."""
        if now-self._players_at<1:
            return
        self._players_at = now
        self.told_by_players = ()
        if self.recap and all(self.names) and self._recap_for!=self.names:
            self._recap_for,self.known_players = self.names,rekap.known_players(self.recap)
        first,second = (self.known_players.get(name,()) for name in self.names)
        if not first and not second or len(teams)!=2 or form.direction() is None:
            return
        seen = [(p["squad"],*p["name"]) for p in form.players if sum(p["names"].values())>=5]
        squad = rekap.teams_told(seen,first,second)
        if squad is not None:
            self.told_by_players = tuple(teams[::1 if form.team(squad)==0 else -1])

    def observe_scorer(self,teams,side,key):
        """The only team seen at the goal just before it scored: a check on the sides."""
        if len(teams)==2 and all(self.names):
            self._add_side(tuple(teams[::1 if "ab"[side]==key else -1]),self.GOAL)

    def _add_side(self,pair,weight):
        self.sides[pair] = min(self.MOST,self.sides.get(pair,0)+weight)

    def team_order(self,patterns):
        return self.team_source(patterns)[0]

    def team_source(self,patterns):
        """1 or -1 when team a is named first or second, else None; and how it is known."""
        if patterns.board_order is not None:
            return patterns.board_order,"Manual"
        teams = tuple(patterns.tracker.teams)
        if len(teams)!=2:
            return None,""
        first,second = self.sides.get(teams,0),self.sides.get(teams[::-1],0)
        order,most = (1,first) if first>second else (-1,second)
        agreed = most>=4*min(first,second)
        if set(teams)==set(self.auto_mapping):
            shown = 1 if self.auto_mapping[teams[0]]==0 else -1
            if shown==order or most<self.MOST or not agreed:
                return shown,"Warna papan"
        needed = self.HINTED if self.pale_pair==teams[::order] else self.SURE
        if most>=needed and agreed:
            return order,"Sisi lapangan"
        if set(self.told_by_players)==set(teams) and (most<self.HINTED or self.told_by_players==teams[::order]):
            return (1 if self.told_by_players==teams else -1),"Pemain"
        return None,""

    def observe_board(self,values,now=None):
        now = time.monotonic() if now is None else now
        names = values.get("nama_1"),values.get("nama_2")
        complete = all(names) and names[0]!=names[1]
        clock = values.get("menit")
        total = int(clock[:-3])*60+int(clock[-2:]) if clock else None
        fits = total is not None and not clock_jumped(self._clock_seconds,total,now-(now if self.clock_seen is None else self.clock_seen))
        if complete and all(self.names) and names!=self.names and all(
                a==b or misread(a,b) or fits and mended(a,b) for a,b in zip(self.names,names)):
            self.names = names
        changed = complete and all(old and old!=new for old,new in zip(self.names,names))
        early = total is not None and total<600 and (self._clock_seconds or 0)>=2700
        restart = (values.get("skor_1"),values.get("skor_2"))==(0,0) and self.score not in (None,(0,0))
        transition = self._last_transition is not None and now-self._last_transition<30
        new_match = False
        pair = values.get("skor_1"),values.get("skor_2")
        if complete and names==self.names:
            self.names_seen = now
            self._other = None
        elif complete and not any(self.names) and self._released:
            new_match = self.after_release(names,total,now)
        elif complete:
            earlier = self._other
            if self.other_match(names,total,now):
                self._leave(self.names_seen)
                if earlier and earlier[0]==names and earlier[5] is not None:
                    self.observe_clock(f"{earlier[5]//60:02d}:{earlier[5]%60:02d}",earlier[2])
                new_match = True
            elif fits and any(a==b and other not in TEAM_CODES for a,b,other in zip(self.names,names,names[::-1])):
                # Still this match, one name misread; a known one may be the next match of the same team.
                # GE RR for GER once made four minutes of play look like they came after the match,
                # and the next one got them.
                self.names_seen = now
        if new_match:
            changed = early = restart = False
            if None not in pair:
                self.score = pair
        # During a channel switch the clock can be missing or jump either way.
        # Require two confirmed team pairs and matching score after a break.
        switched = False
        if transition and changed and None not in pair and set(names)!=set(self.names):
            prior = self._switch_candidate
            self._switch_candidate = names,pair,now
            switched = bool(prior and prior[:2]==(names,pair) and 0<now-prior[2]<=12)
        elif complete:
            self._switch_candidate = None
        if switched:
            self._leave(self.names_seen)
            self.score = pair
            new_match = True
        elif early and (changed or (restart and transition)):
            previous = self._next_match
            self._next_match = names,total,now
            if not previous or names!=previous[0] or not (0<total-previous[1]<=180 and now-previous[2]<=12):
                return False
            self._leave(self.names_seen)
            self.observe_clock(f"{previous[1]//60:02d}:{previous[1]%60:02d}",previous[2])
            new_match = True
        elif changed:
            return False
        elif total is not None:
            self._next_match = None
        if complete and not any(self.names):
            self.names = names
            self.names_seen = now
        if early and not new_match:
            return False
        self.observe_clock(clock,now)
        if "skor_1" in values and "skor_2" in values and (not changed or new_match):
            pair = values["skor_1"],values["skor_2"]
            if self.score is None or pair==self.score or pair in (
                    (self.score[0]+1,self.score[1]),(self.score[0],self.score[1]+1)):
                self.observe(pair,now=now)
            elif complete and names==self.names and clock and not transition:
                # BoardReader already requires repeated digits. Resync a stale
                # score after three further agreements without inventing a goal.
                if self._candidate!=pair:
                    self._candidate,self._repeats = pair,0
                self._repeats += 1
                if self._repeats>=3:
                    self.score = pair
                    self._goals.clear()
                    self.last_goal_at = None
        return new_match

    def expire_clock(self,now,paused=False):
        self.estimated = None
        if paused:
            self.rates.clear()
            self._last_transition = now
        if self.clock_seen is not None and now-self.clock_seen>8:
            self.clock = None
        elif self.clock and len(self.rates)>=2 and now-self.clock_seen>=.5 and not self.standing(now):
            speed = float(np.median(self.rates))
            if max(self.rates)-min(self.rates)<=.35*speed:
                total = self._clock_seconds+round((now-self.clock_seen)*speed)
                if not any(self._clock_seconds<edge<=total for edge in (2700,5400,6300,7200,7860)):
                    self.estimated = f"~{total//60:02d}:{total%60:02d}"

    def standing(self,now):
        """Whether the clock all but stands: both games stop it while the ball is out of play."""
        if not self.ticks or not 0<=now-self.ticks[-1][0]<=4:
            return False
        t,total = self.ticks[-1]
        before = next(((u,seconds) for u,seconds in reversed(self.ticks) if t-u>=2),None)
        usual = float(np.median(self.paces)) if len(self.paces)>=5 else 5.
        return before is not None and t-before[0]<=8 and total-before[1]<=.22*usual*(t-before[0])

    def shown_clock(self):
        return self.estimated or self.clock or ""

    def display_names(self):
        return tuple(manual or read for manual,read in zip(self.manual_names,self.names))

    def board_text(self):
        a,b = self.display_names()
        score = " - ".join(map(str,self.score)) if self.score else "? - ?"
        return f"{self.shown_clock() or '--:--'}   |   {a or 'Tim 1'}   {score}   {b or 'Tim 2'}"

    def observe(self, score, clock=None, now=None):
        now = time.monotonic() if now is None else now
        self.observe_clock(clock)
        goal_scored = False
        if score is None:
            self._candidate = None
            self._repeats = 0
        else:
            is_decrease = self.score is not None and (score[0] < self.score[0] or score[1] < self.score[1])
            required = 3 if is_decrease else 2
            if score != self._candidate:
                self._candidate,self._candidate_at = score,now
                self._repeats = 0
            self._repeats += 1
            if self._repeats >= required and score != self.score:
                if self.score is not None:
                    if sum(score) > sum(self.score) and not is_decrease:
                        self._goals.append(now)
                        self.last_goal_at = now
                        goal_scored = True
                    elif score == (0, 0):
                        self._goals.clear()
                        self.last_goal_at = None
                        self.started_at = now
                self.score = score
        cutoff = now - 180.0
        while self._goals and self._goals[0] < cutoff:
            self._goals.popleft()
        return goal_scored

    def goal_seen_once(self,now):
        """A goal needs a second reading, and a replay often hides the board a few seconds after it.

        Without the same two names beside it, it may be the score of another match.
        """
        return (self.score is not None and self._candidate is not None and self._repeats==1
                and sum(self._candidate)==sum(self.score)+1 and self.names_seen==self._candidate_at and now-self._candidate_at<5)

    def recent_goals(self, now=None):
        now = time.monotonic() if now is None else now
        cutoff = now - 180.0
        while self._goals and self._goals[0] < cutoff:
            self._goals.popleft()
        return len(self._goals)

    def seconds_since_goal(self, now=None):
        now = time.monotonic() if now is None else now
        ref = self.last_goal_at if self.last_goal_at is not None else self.started_at
        return max(0.0, now - ref)

    def status_text(self, now=None):
        score_str = f"{self.score[0]} - {self.score[1]}" if self.score is not None else "— - —"
        clock_str = self.clock if self.clock is not None else "—:—"
        return f"Skor: {score_str}   |   Menit: {clock_str}   |   Gol (3m): {self.recent_goals(now)}"


def resolve_video_source(source, qualities="480p,480p30,360p,360p30,720p,720p30,best"):
    if source.startswith(("http://", "https://")):
        try:
            import streamlink
        except ImportError as error:
            raise RuntimeError("streamlink belum terpasang di virtual environment.") from error
        streams = streamlink.streams(source)
        if not streams:
            raise RuntimeError(f"Stream tidak ditemukan atau channel sedang offline: {source}")
        for name in (item.strip() for item in qualities.split(",") if item.strip()):
            if name in streams:
                return streams[name].url, name, True
        fallback = "best" if "best" in streams else next(iter(streams))
        return streams[fallback].url, fallback, True
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"File video tidak ditemukan: {source}")
    return str(path), "file", False


class StreamFrameReader:
    def __init__(self, media_url, is_live=True, width=640, height=360, fps=25, crops=(), crop_scale=4.0):
        self.width = width
        self.height = height
        self.fps = fps
        self.crops = list(crops)
        if self.crops:
            spans = [(x2 - x1) * width for x1, _, x2, _ in self.crops]
            factor = min(crop_scale, width / sum(spans))
            self.crop_sizes = [
                (max(2, int(span * factor)), max(2, int((y2 - y1) * height * factor)))
                for span, (_, y1, _, y2) in zip(spans, self.crops)
            ]
            self.strip_height = max(h for _, h in self.crop_sizes)
        else:
            self.crop_sizes = []
            self.strip_height = 0
        self._main_bytes = width * height * 3
        self._frame_bytes = width * (height + self.strip_height) * 3
        self._lock = threading.Lock()
        self._queue = deque(maxlen=max(30, fps * 2))
        self._stop = False
        self.ended = False
        self.error = None
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-re"]
        if is_live:
            cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
        cmd.extend(["-i", media_url, *self._filter_args(), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # stderr harus terus dikuras: pipa yang penuh membuat ffmpeg berhenti.
        self._errors = deque(maxlen=5)
        self._error_thread = threading.Thread(target=self._error_loop, daemon=True)
        self._error_thread.start()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _error_loop(self):
        try:
            for line in iter(self._proc.stderr.readline, b""):
                text = line.decode(errors="replace").strip()
                if text:
                    self._errors.append(text)
                    print(f"ffmpeg: {text}", flush=True)
        except (OSError, ValueError):
            pass  # pipa ditutup oleh close()

    def _filter_args(self):
        if not self.crops:
            return ["-vf", f"fps={self.fps},scale={self.width}:{self.height}"]
        labels = "".join(f"[c{i}]" for i in range(len(self.crops)))
        chains = [
            f"[0:v]fps={self.fps},format=rgb24,split={len(self.crops) + 1}[m]{labels}",
            f"[m]scale={self.width}:{self.height}[main]",
        ]
        for i, ((x1, y1, x2, y2), (w, h)) in enumerate(zip(self.crops, self.crop_sizes)):
            chains.append(
                f"[c{i}]crop=w=iw*{x2 - x1:.6f}:h=ih*{y2 - y1:.6f}:x=iw*{x1:.6f}:y=ih*{y1:.6f},"
                f"scale={w}:{h}:flags=lanczos,pad={w}:{self.strip_height}[s{i}]"
            )
        strips = "".join(f"[s{i}]" for i in range(len(self.crops)))
        stack = f"hstack=inputs={len(self.crops)}," if len(self.crops) > 1 else ""
        chains.append(f"{strips}{stack}pad={self.width}:{self.strip_height}[strip]")
        chains.append("[main][strip]vstack")
        return ["-filter_complex", ";".join(chains)]

    def split(self, raw):
        main = raw[:self._main_bytes]
        if not self.crops:
            return main, []
        strip = np.frombuffer(raw, dtype=np.uint8, offset=self._main_bytes).reshape(self.strip_height, self.width, 3)
        crops, x = [], 0
        for w, h in self.crop_sizes:
            crops.append(strip[:h, x:x + w])
            x += w
        return main, crops

    def _reader_loop(self):
        try:
            while not self._stop:
                chunks = []
                remaining = self._frame_bytes
                while remaining > 0:
                    chunk = self._proc.stdout.read(remaining)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                if remaining > 0:
                    break
                raw = b"".join(chunks)
                with self._lock:
                    self._queue.append(raw)
        except OSError as error:
            if not self._stop:
                self.error = str(error)
        finally:
            if not self._stop:
                self._error_thread.join(timeout=2)
                if self.error is None and self._errors:
                    self.error = " | ".join(self._errors)
            self.ended = True

    def pop_frame(self):
        with self._lock:
            if not self._queue:
                return None
            # Jika antrean terlalu menumpuk (> 1 detik), lompat ke frame lebih baru.
            while len(self._queue) > self.fps:
                self._queue.popleft()
            return self._queue.popleft()

    def close(self):
        self._stop = True
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._proc.stdout:
            self._proc.stdout.close()
        if self._proc.stderr:
            self._proc.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def goal_potential_advice(tempo_res, match_res, score_tracker=None):
    t_level, _, _, tempo_index, _avg_pan, _avg_player, _cuts = tempo_res
    m_pattern, _, _, attacks_pm, reversals_pm, stall_ratio, _replays = match_res
    if m_pattern is None or t_level is None:
        return None, "Potensi Gol: Mengumpulkan data...", "#555555", 0

    points = min(25.0, (tempo_index / 80.0) * 25.0)
    points += min(20.0, (attacks_pm / 4.0) * 12.0 + (reversals_pm / 5.0) * 8.0)
    reasons = []
    if attacks_pm >= 3.0:
        reasons.append("kamera aktif")
    elif tempo_index >= 60.0:
        reasons.append("tempo tinggi")

    if stall_ratio >= 35.0:
        points -= min(30.0, (stall_ratio - 25.0) * 0.8)
        reasons.append("banyak diam/jeda")
    elif stall_ratio < 20.0:
        points += 10.0
        reasons.append("minim jeda")

    if score_tracker is not None and score_tracker.score is not None:
        total_goals = sum(score_tracker.score)
        score_diff = abs(score_tracker.score[0] - score_tracker.score[1])
        recent_goals = score_tracker.recent_goals()
        minute = None
        if score_tracker.clock and ":" in score_tracker.clock:
            try:
                minute = int(score_tracker.clock.split(":", 1)[0])
            except ValueError:
                minute = None
        if minute is not None and minute >= 5:
            goals_per_30m = total_goals / (minute / 30.0)
            if goals_per_30m >= 1.8 and minute < 82:
                points += 20.0
                reasons.append(f"{total_goals} gol s/d mnt {minute}")
            elif total_goals == 0 and minute >= 45:
                points -= 18.0
                reasons.append(f"0-0 di mnt {minute}")
            if score_diff <= 1 and 50 <= minute <= 84 and tempo_index >= 50.0:
                points += 12.0
                reasons.append("skor ketat babak 2")
            if minute >= 86:
                points -= 25.0
                reasons.append("waktu hampir habis")
        if recent_goals >= 1 and (minute is None or minute < 85):
            points += 10.0
            reasons.append(f"{recent_goals} gol (3m)")

    potential = int(round(max(0.0, min(100.0, points))))
    if potential >= 68:
        level, color = "TINGGI", "#a81818"
    elif potential >= 42:
        level, color = "SEDANG", "#825500"
    else:
        level, color = "RENDAH", "#146b31"
    detail = ", ".join(reasons[:3]) if reasons else "pertandingan stabil"
    return level, f"Potensi Gol: {level} ({potential}/100) — {detail}", color, potential


class ReportClock:
    def __init__(self,patterns,tempo,logger,now,board=None):
        self.board = board
        self.patterns,self.tempo,self.logger = patterns,tempo,logger
        self.start = now
        self.elapsed = 0
        self.history = deque(maxlen=4)
        self.longer = deque(maxlen=60)      # reports of the last quarter of an hour, also of breaks
        self.pace = Pace()
        self.minute = ""
        self.told,self.same = "",0      # the last line on the terminal, and how often the same pause came after it
        self.active = True

    def next_match(self,tempo,now):
        locked = self.patterns.tracker.locked_at
        left = getattr(self.board,"left_at",None)
        began = self.patterns.began
        if self.patterns.tracker.teams and None not in (locked,left,began) and began>left and not self.patterns.resumed:
            # Everything counted so far was seen after the previous match had
            # gone. Only the names on the board were read later.
            self.patterns.resumed = time.time()-(time.monotonic()-began),now
        elif self.patterns.tracker.teams and locked is not None and left is not None and locked>left:
            # These teams were recognised after the previous match had gone.
            self.patterns.reset_stats()
            self.patterns.tracker.locked_at = locked
        else:
            self.patterns.reset()
        self.patterns.board = self.patterns.saved = None      # those were of the previous match
        self.tempo,self.start,self.elapsed = tempo,now,0
        self.history.clear()
        self.longer.clear()
        self.pace.reset()
        self.minute = ""
        self.told,self.same = "",0
        self.logger.next_match(now)

    def tick(self,now):
        while now>=self.start+self.elapsed+15:
            self.elapsed += 15
            end = self.start+self.elapsed
            stamp = time.strftime("%H:%M:%S",time.localtime(time.time()-(now-end)))
            evidence = self.patterns.report_15(end)
            evidence["jenis_tempo"] = "Visual"
            level,index = self.tempo.interval(end,evidence)
            row = dict(waktu=stamp,detik=self.elapsed,tempo=level,indeks_tempo=index,**evidence)
            board = self.board if now-end<1 else None
            names = board.display_names() if board else ("","")
            row.update(menit=board.shown_clock() if board else "",
                       sumber_menit=("Estimasi" if board.estimated else "OCR" if board.clock else "") if board else "",
                       laga=self.logger.match_number,
                       skor="-".join(map(str,board.score)) if board and board.score else "",
                       nama_1=names[0],nama_2=names[1],
                       warna_a=row["tim_a"],warna_b=row["tim_b"])
            if board:
                self.patterns.form.follow_clock(end,minute_of(row["menit"]))
                board.check_official(self.patterns)
            row.update(official_fields(board.official_said() if board else {}))
            order,known = board.team_source(self.patterns) if board else (None,"")
            if order and board.score:
                clock = board._clock_seconds
                self.patterns.board = (*board.score[::order],"" if clock is None else int(clock//60))
                counted = board.official.counted("tepat",order,self.patterns.aimed(),1.) if "tepat" in board.official_said() else None
                if counted:
                    self.patterns.count_saves(counted,board.score[::order],order,end)
            row["pemetaan_tim"] = known if order and all(names) else ""
            if all(names) and names[0]!=names[1] and order is not None:
                names = names[::order]
                mapping = dict(zip((row["tim_a"],row["tim_b"]),names))
                for key in ("menyerang","bertahan","kesimpulan","tim_a","tim_b"):
                    row[key] = re.sub(r"\b(?:"+"|".join(map(re.escape,mapping))+r")\b",
                                      lambda m:mapping[m.group()],row[key])
            if row["pola"]=="JEDA":
                row.update(tempo="JEDA",indeks_tempo="",jenis_tempo="-")
            elif index=="":
                row["jenis_tempo"] = "-"
            row["tempo_teks"] = row["tempo"]+(f" {row['indeks_tempo']:.1f}/100" if row["indeks_tempo"]!="" else "")
            if row["jenis_tempo"]=="Visual":
                row["tempo_teks"] += " (visual)"
            # Camera movement alone says too little about the tempo of a match.
            self.pace.add(row["indeks_tempo"] if row["jenis_tempo"]=="Permainan" and row["indeks_tempo"]!="" else None)
            row.update(tren_tempo="",selisih_tempo="",**self.pace.stats())
            if self.history and row["indeks_tempo"]!="" and self.history[0]["jenis_tempo"]==row["jenis_tempo"]:
                delta = round(index-self.history[0]["indeks_tempo"],1)
                trend = "Naik" if delta>=5 else "Turun" if delta<=-5 else "Stabil"
                row.update(tren_tempo=trend,selisih_tempo=delta)
                row["tempo_teks"] += f" | {trend} {delta:+.1f}"
            row["gelombang"] = (f"Gerak maju: {row['tim_a']} {row['gelombang_a']} | {row['tim_b']} {row['gelombang_b']}"
                                if row["gelombang_a"]!="" else "Gelombang belum terukur")
            opening = self.patterns.openness(60,end)
            opening.update(self.patterns.boxes.stats(60,end))
            row.update({key+"_30s":value for key,value in self.patterns.boxes.stats(30,end).items()})
            row.update({key+"_60s":value for key,value in opening.items()})
            entries = self.patterns.entries.stats(end)
            entries.update(self.patterns.attacks.stats(end))
            entries.update(self.patterns.shots.stats(end))
            entries.update(self.patterns.results.stats(end,self.patterns.shots.done))
            entries.update(self.patterns.corners.stats(end))
            entries.update(self.patterns.cuts.stats(end))
            entries.update(self.patterns.cuts.losses(end))
            entries.update(self.patterns.duels.stats(end))
            entries.update(self.patterns.missed.stats(end))
            entries.update(self.patterns.free.stats(end))
            entries.update(big_chance_stats(self.patterns,end))
            entries.update(self.patterns.support.stats(end))
            entries.update(self.patterns.players_stats())
            entries.update(self.patterns.mistakes.stats(end))
            quality = self.patterns.quality_report(end)[0]
            entries.update(quality)
            entries.update(self.patterns.headers.stats(end))
            entries.update(self.patterns.chances.stats(end))
            entries.update(self.patterns.weak.stats(end))
            entries.update(self.patterns.exposures.stats(end))
            entries.update(self.patterns.possession.held_by(end))
            row.update(entries)
            old = self.patterns.resumed
            row["dilanjutkan_sejak"] = time.strftime("%H:%M",time.localtime(old[0])) if old else ""
            # Too few analysed pictures make the ball and shots disappear.
            row["gambar_per_detik"] = round(sum(end-15<s[0]<=end for s in self.patterns.samples)/15,1)
            chance = another_goal(minute_of(row["menit"]))
            row["peluang_gol_lagi"] = "" if chance is None else chance
            row["peluang_gol_1"],row["peluang_gol_2"] = by_side(row) or ("","")
            likely = self.patterns.signals(team_chances(row))
            row.update({f"sinyal_gol_{key}":signals_list(likely,key) for key in "ab"})
            minute = minute_of(row["menit"])
            if minute is not None:
                self.patterns.seen_from = min(minute,self.patterns.seen_from or minute)
            row["dibaca_sejak_menit"] = "" if self.patterns.seen_from is None else round(self.patterns.seen_from,1)
            signs = late_signs(row)
            row["tanda_menit_60"] = "" if signs is None else len(signs)
            why = stalled([row,*self.history])
            row["mandek_60s"] = "" if why is None else "YA" if why else "TIDAK"
            self.longer.appendleft(row)
            why = fading(self.longer)
            row["kendur"] = "" if why is None else why or "TIDAK"
            why = goalless(self.longer)
            row["belum_gol"] = "" if why is None else why or "TIDAK"
            before = late_text(self.history)
            self.history.appendleft(row)
            if late_text(self.history) and not before and self.elapsed%60:      # else the minute report says it
                print(f"{stamp}  {late_text(self.history)}",flush=True)
            board_line = board.board_text()+"\n" if board and (board.clock or board.score or any(names)) else ""
            unsure = " (belum yakin)" if row["keyakinan"]=="RENDAH" else ""
            # A stream that stopped would fill the terminal with the same line.
            told,self.told = self.told,plain(row["kesimpulan"])+unsure
            self.same = self.same+1 if row["pola"]=="JEDA" and self.told==told else 0
            if self.same<2:
                print(f"{stamp}  {self.told}"+(f"  |  {board_line.strip()}" if board_line else ""),flush=True)
            elif self.same==2:
                print(f"{stamp}  Masih jeda. Baris yang sama tidak ditulis lagi sampai ada perubahan.\n",flush=True)
            try:
                self.logger.write_15(row)
            except OSError as error:
                print(f"Gagal menyimpan CSV 15 detik: {error}",flush=True)
            if self.elapsed%60==0:
                summary = minute_summary(list(reversed(self.history)))
                summary.update(opening)
                summary.update(entries)
                self.minute = summary["ringkas"]
                if self.same<2:
                    shown = dict(zip((row["warna_a"],row["warna_b"]),(row["tim_a"],row["tim_b"])))
                    print(f"{stamp}  {openness_text(opening,names=shown)}  |  {pace_text(row)}",flush=True)
                    if points_text(opening,shown):
                        print(f"{stamp}  {points_text(opening,shown)}",flush=True)
                    for line in filter(None,self.patterns.squads_text((row["tim_a"],row["tim_b"])).split("\n")):
                        print(f"{stamp}  {line}",flush=True)
                    for line in filter(None,quality_text(quality,(row["tim_a"],row["tim_b"])).split("\n")):
                        print(f"{stamp}  {line}",flush=True)
                    for line in filter(None,self.patterns.deeds_text((row["tim_a"],row["tim_b"])).split("\n")):
                        print(f"{stamp}  {line}",flush=True)
                    if support_text(row,(row["tim_a"],row["tim_b"])):
                        print(f"{stamp}  {support_text(row,(row['tim_a'],row['tim_b']))}",flush=True)
                    if signals_text(likely,dict(a=row["tim_a"],b=row["tim_b"])):
                        print(f"{stamp}  {signals_text(likely,dict(a=row['tim_a'],b=row['tim_b']))}",flush=True)
                    if late_text(self.history):
                        print(f"{stamp}  {late_text(self.history)}",flush=True)
                    if fading_text(row):
                        print(f"{stamp}  {fading_text(row)}",flush=True)
                    if goalless_text(row):
                        print(f"{stamp}  {goalless_text(row)}",flush=True)
                    if stalled_text(self.history):
                        print(f"{stamp}  {stalled_text(self.history)}",flush=True)
                    if prediction_text(row["menit"]):
                        print(f"{stamp}  {prediction_text(row['menit'])}",flush=True)
                    print(flush=True)
                try:
                    self.logger.write_60(summary)
                except OSError as error:
                    print(f"Gagal menyimpan CSV 60 detik: {error}",flush=True)
                # Kept up to date, so it survives an unexpected shutdown.
                self.logger.write_summary()
        return ceil(self.start+self.elapsed+15-now)

    def run(self,root,display):
        def update():
            if self.active:
                seconds = self.tick(time.monotonic())
                display(self.history,seconds,self.minute)
                root.after(250,update)
        update()


class AnalysisLogger:
    def __init__(self, log_arg):
        self.match_number = 1
        self._file = None
        self._writer = None
        self._last_write = 0.0
        self._history = None
        self._short = None
        self._minute = None
        self._goals = None
        self._deadline = None
        self._recap = None
        self.path = None
        if not log_arg:
            return
        if log_arg == "auto":
            out_dir = AREA_PATH.parent / "rekaman"
            out_dir.mkdir(parents=True, exist_ok=True)
            self.path = out_dir / time.strftime("analisis_%Y%m%d_%H%M%S.csv")
        else:
            self.path = Path(log_arg)
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "waktu", "skor", "menit", "gol_3m", "tempo", "indeks_tempo", "kamera_px_d",
            "pemain_persen", "cut", "pola", "serangan_per_menit", "balik_arah_per_menit",
            "diam_persen", "replay", "potensi_gol", "skor_potensi", *MatchPatterns.columns(),
        ])

    def write_15(self,row):
        if not self.path:
            return
        if self._short is None:
            path = self.path.with_name(self.path.stem+"_15s.csv")
            self._short = path.open("w",newline="",encoding="utf-8")
            self._reports = csv.DictWriter(self._short,fieldnames=list(row))
            self._reports.writeheader()
        self._reports.writerow(row)
        self._short.flush()

    def write_goal(self,row):
        if not self.path:
            return
        if self._goals is None:
            path = self.path.with_name(self.path.stem+"_gol.csv")
            self._goals = path.open("w",newline="",encoding="utf-8")
            self._scored = csv.DictWriter(self._goals,fieldnames=["waktu","laga",*row])
            self._scored.writeheader()
        self._scored.writerow(dict(waktu=time.strftime("%H:%M:%S"),laga=self.match_number,**row))
        self._goals.flush()

    def write_signals(self,watch,name="sinyal",fields=SIGNAL_FIELDS):
        """The whole small file again, because the outcome of a signal comes later."""
        if not self.path or not watch.changed:
            return
        path = self.path.with_name(self.path.stem+f"_{name}.csv")
        fresh = path.with_suffix(".tmp")
        try:
            with fresh.open("w",newline="",encoding="utf-8") as file:
                writer = csv.DictWriter(file,fieldnames=fields)
                writer.writeheader()
                writer.writerows(watch.rows)
            fresh.replace(path)
        except OSError as error:            # open in another program; the next poll tries again
            if not watch.failed:
                print(f"Gagal menyimpan catatan {name}: {error}",flush=True)
            watch.failed = True
        else:
            watch.changed = watch.failed = False

    def write_60(self,row):
        if not self.path:
            return
        if self._minute is None:
            path = self.path.with_name(self.path.stem+"_60s.csv")
            self._minute = path.open("w",newline="",encoding="utf-8")
            self._summaries = csv.DictWriter(self._minute,fieldnames=list(row))
            self._summaries.writeheader()
        self._summaries.writerow(row)
        self._minute.flush()

    def write_summary(self):
        """The readable page for this session, or None when there is no data."""
        if self._short is None:
            return None
        try:
            return ringkasan.write(self.path.with_name(self.path.stem+"_15s.csv"))
        except (OSError,ValueError,KeyError) as error:
            print(f"Ringkasan gagal dibuat: {error}",flush=True)
            return None

    def write_recap(self):
        """One line per match in rekap_laga.csv, and the page made from it."""
        if self._short is None:
            return
        try:
            lines = rekap.update(self.path.parent)
        except PermissionError:
            print(f"Rekap laga belum diperbarui: tutup dulu {rekap.TABLE} di program lain.",flush=True)
        except (OSError,ValueError,KeyError) as error:
            print(f"Rekap laga gagal dibuat: {error}",flush=True)
        else:
            mine = [q for q in lines if self.path.stem+"_15s.csv" in q["catatan"]]
            if mine:
                q = max(mine,key=lambda q:q["selesai"])
                print(f"Rekap laga: {q['tim_1']} {q['skor_akhir']} {q['tim_2']} tercatat, {len(lines)} laga di {self.path.parent/rekap.PAGE}",flush=True)

    def next_match(self,now):
        self.match_number += 1
        if self._short is not None and (self._recap is None or not self._recap.is_alive()):
            self._recap = threading.Thread(target=self.write_recap,daemon=True)     # the window must not wait for it
            self._recap.start()
        if self._deadline is not None:
            self._deadline,self._elapsed = now+30,0

    def record_interval(self, patterns, now, score):
        if not self.path:
            return
        if self._deadline is None:
            self._deadline = now + 30
            self._elapsed = 0
            path = self.path.with_name(self.path.stem + "_30s.csv")
            self._history = path.open("w", newline="", encoding="utf-8")
            self._intervals = csv.writer(self._history)
            self._intervals.writerow(["detik","skor","menit","tim_a","tim_b","laga",*patterns.fields,
                                      "momentum_a_60s","momentum_b_60s","momentum_a_120s","momentum_b_120s"])
            print(f"Catatan disimpan di: {path.parent}", flush=True)
        while now >= self._deadline:
            data = patterns.metrics(30,self._deadline)
            longer = [patterns.metrics(sec,self._deadline,False) for sec in (60,120)]
            self._elapsed += 30
            current = now-self._deadline < 1
            result = "-".join(map(str,score.score)) if current and score and score.score else ""
            clock = score.shown_clock() if current and score else ""
            self._intervals.writerow([self._elapsed,result,clock,*(patterns.tracker.teams or ("","")),self.match_number,
                                      *(data.get(k,"") for k in patterns.fields),
                                      *(row.get(k,"") for row in longer for k in ("momentum_a","momentum_b"))])
            self._history.flush()
            self._deadline += 30

    def maybe_write(self, tempo_res, match_res, score_tracker=None, advice_res=None, player_values=None):
        if self._writer is None:
            return
        now = time.monotonic()
        if now - self._last_write < 10.0:
            return
        self._last_write = now
        t_level, _, _, t_idx, avg_pan, avg_player, cuts = tempo_res
        m_pattern, _, _, attacks_pm, reversals_pm, stall_ratio, replays = match_res
        score_str = f"{score_tracker.score[0]}-{score_tracker.score[1]}" if (score_tracker and score_tracker.score) else ""
        clock_str = score_tracker.clock if (score_tracker and score_tracker.clock) else ""
        recent_goals = score_tracker.recent_goals() if score_tracker else 0
        adv_level = advice_res[0] if advice_res and advice_res[0] else ""
        adv_score = advice_res[3] if advice_res else 0
        if callable(player_values):
            player_values = player_values()
        self._writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            score_str,
            clock_str,
            recent_goals,
            t_level or "",
            f"{t_idx:.1f}",
            f"{avg_pan:.1f}",
            f"{avg_player:.1f}",
            cuts,
            m_pattern or "",
            f"{attacks_pm:.2f}",
            f"{reversals_pm:.2f}",
            f"{stall_ratio:.1f}",
            replays,
            adv_level,
            adv_score,
            *(player_values or [""]*len(MatchPatterns.columns())),
        ])
        self._file.flush()

    def write_trail(self,patterns,now,everything=False):
        if self.path and patterns.trail is None:
            patterns.trail = Trail()
        elif self.path:
            patterns.trail.save(self.path.with_name(self.path.stem+TRAIL),now,self.match_number,patterns.tracker.teams,everything)

    def close(self):
        if self._goals:
            self._goals.close()
        if self._minute:
            self._minute.close()
        if self._short:
            self._short.close()
            page = self.write_summary()
            if self._recap is not None:
                self._recap.join(10)
            self.write_recap()
            self._short = None
            if page:
                print(f"Ringkasan pertandingan: {page}",flush=True)
        if self._history:
            self._history.close()
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def add_player_panel(root, dashboard=None, board=None):
    panel = tk.Frame(dashboard.details if dashboard else root)
    panel.pack(padx=8)
    label = StableLabel(panel, text="Mengenali warna kaus...", font=("Segoe UI", 10, "bold"), fg="#075c65")
    label.pack()
    patterns = MatchPatterns()

    def refresh():
        label.config(text=patterns.report()[0])

    def swap():
        patterns.swap()
        refresh()

    def reset():
        print("Kenali ulang: kunci tim dilepas oleh pengguna.",flush=True)
        if patterns.remember:
            patterns.remember()
        patterns.reset(keep_tempo=True)
        if board and board.clock_seen is not None and time.monotonic()-board.clock_seen>12:
            board.release()
        refresh()

    def configure_teams():
        colors = ("Merah", "Putih", "Biru", "Kuning", "Hijau", "Oranye", "Gelap")
        dialog = tk.Toplevel(root)
        dialog.title("Tim kita dan sisi gawang")
        teams = patterns.tracker.teams or colors[:2]
        ours, opponent = (tk.StringVar(dialog, v) for v in teams)
        goal = tk.StringVar(dialog,"Kiri" if patterns.tracker.direction==1 else "Kanan")
        referee = tk.StringVar(dialog,patterns.tracker.referee or "Otomatis")
        exclude_ref = tk.BooleanVar(dialog,bool(patterns.tracker.referee))
        assistants = tk.BooleanVar(dialog,patterns.tracker.assistants)
        orders = {"Otomatis":None,"Atas / kiri":1,"Bawah / kanan":-1}
        order = tk.StringVar(dialog,next(k for k,v in orders.items() if v==patterns.board_order))
        for title,var in (("Tim kita (A)",ours),("Tim lawan (B)",opponent)):
            tk.Label(dialog,text=title).pack(padx=18)
            tk.OptionMenu(dialog,var,*colors).pack()
        tk.Label(dialog,text="Warna kaus wasit").pack(padx=18)
        tk.OptionMenu(dialog,referee,"Otomatis",*colors).pack()
        tk.Checkbutton(dialog,text="Abaikan wasit",variable=exclude_ref).pack()
        tk.Checkbutton(dialog,text="Abaikan asisten di garis samping",variable=assistants).pack()
        tk.Label(dialog,text="Gawang yang dijaga tim kita").pack(padx=18)
        tk.OptionMenu(dialog,goal,"Kiri","Kanan").pack()
        tk.Label(dialog,text="Posisi tim kita di papan skor").pack()
        tk.OptionMenu(dialog,order,*orders).pack()
        corrections = []
        if board:
            tk.Label(dialog,text="Koreksi nama (kosong = OCR)").pack()
            for i,position in enumerate(("Atas / kiri","Bawah / kanan")):
                line = tk.Frame(dialog)
                line.pack()
                tk.Label(line,text=position,width=15).pack(side="left")
                value = tk.StringVar(dialog,board.manual_names[i])
                tk.Entry(line,textvariable=value,width=18).pack(side="left")
                corrections.append(value)
        tk.Label(dialog,text="Tim dan sisi dikunci sampai Kenali ulang.\n"
                      "Gunakan Balik babak saat bertukar sisi.").pack(padx=12,pady=5)

        def apply_colors():
            if ours.get()==opponent.get():
                messagebox.showwarning("Warna", "Pilih dua warna berbeda.", parent=dialog)
                return
            if board:
                names = tuple(v.get().strip().upper() for v in corrections)
                if any(name and not re.fullmatch(r"[A-Z0-9][A-Z0-9 .'-]{0,22}",name) for name in names) or (names[0] and names[0]==names[1]):
                    messagebox.showwarning("Nama tim","Gunakan dua nama berbeda, maksimal 23 karakter.",parent=dialog)
                    return
                board.manual_names = names
            patterns.configure_sides(ours.get(),opponent.get(),goal.get(),
                                     referee.get() if exclude_ref.get() else None,assistants.get())
            patterns.board_order = orders[order.get()]
            refresh()
            dialog.destroy()

        tk.Button(dialog,text="Terapkan dan mulai ulang",command=apply_colors).pack(pady=8)

    if dashboard:
        dashboard.attach(patterns, configure_teams, swap, reset)
        return patterns, label

    controls = tk.Frame(panel)
    controls.pack()
    tk.Button(controls, text="Atur tim", command=configure_teams).pack(side="left")
    tk.Button(controls, text="Balik babak", command=swap).pack(side="left")
    tk.Button(controls, text="Kenali ulang", command=reset).pack(side="left")
    tk.Label(controls, text="Cek panah | (lari grup A/B) • estimasi").pack(side="left")
    return patterns, label


def update_analysis_labels(
    tempo, analyzer, tempo_label, pattern_label, advice_label,
    score, pan_px, pan_dx, player_motion, peak,
    logger=None, score_tracker=None, players=None, rgb=None, paced=False, now=None,
):
    now = time.monotonic() if now is None else now
    pause = players[0].scene.observe(rgb,now,score,peak) if players and rgb is not None else ""
    tempo_res = tempo.observe(score, pan_px=pan_px, player_motion=player_motion, peak=peak,now=now,pause=pause)
    level, text, color, tempo_index, avg_pan, avg_player, cuts = tempo_res
    tempo_label.config(text=text, fg=color)
    if level is not None and level != tempo.last_level:
        tempo.last_level = level
        debug_print(
            f"{time.strftime('%H:%M:%S')} - Tempo visual: {level} ({tempo_index:.0f}/100, "
            f"kamera {avg_pan:.0f} px/d, pemain {avg_player:.1f}%, cut {cuts}x)",
            flush=True,
        )
    analyzer.observe(score, pan_px=pan_px, pan_dx=pan_dx, player_motion=player_motion, peak=peak,now=now,pause=pause)
    match_res = analyzer.summary(score_tracker=score_tracker)
    pattern, p_text, p_color, attacks_pm, reversals_pm, stall_ratio, replays = match_res
    pattern_label.config(text="Kamera | " + p_text, fg=p_color)
    if pattern is not None and pattern != analyzer.last_pattern:
        analyzer.last_pattern = pattern
        debug_print(
            f"{time.strftime('%H:%M:%S')} - Pola kamera: {pattern} "
            f"(pan {attacks_pm:.1f}/m, balik arah {reversals_pm:.1f}/m, diam {stall_ratio:.0f}%, replay {replays}x)",
            flush=True,
        )
    values = None
    if players is not None:
        patterns, panel = players
        patterns.dead = bool(score_tracker and score_tracker.standing(now))
        patterns.observe(rgb, now, tempo_index if level and level!="TERPUTUS" else None,pause,paced=paced)
        if logger:
            logger.record_interval(patterns, now, score_tracker)
        if not paced or (panel.winfo_viewable() and now-getattr(panel,"last_report",-1)>=.3):
            report, values = patterns.report()
            panel.config(text=report)
            panel.last_report = now
        else:
            # Only build the long report when the CSV writer needs this frame.
            values = lambda: patterns.report()[1]
    if players and patterns.tracker.offline:
        advice_res = (None,"Potensi gol dijeda selama pemulihan YOLO","#bb2222","")
    elif players and patterns.summary(30)[0].startswith(("Tekanan","Terbuka","Sedang")):
        advice_res = goal_potential_advice(tempo_res, match_res, score_tracker=score_tracker)
    else:
        advice_res = (None,"Potensi Gol: menunggu ancaman terukur","#555555","")
    adv_level, adv_text, adv_color, _adv_score = advice_res
    advice_label.config(text=adv_text + " (belum teruji)", fg=adv_color)
    if adv_level is not None and adv_level != getattr(analyzer, "last_advice", None):
        analyzer.last_advice = adv_level
        debug_print(f"{time.strftime('%H:%M:%S')} - {adv_text}", flush=True)
    if logger is not None:
        logger.maybe_write(tempo_res, match_res, score_tracker=score_tracker, advice_res=advice_res,
                           player_values=values)
    return now


def update_score(detector, score_tracker, score_rgb, debug_dir=None):
    detector.observe(luminance(score_rgb))
    if score_tracker.observe(detector.score):
        print(
            f"{time.strftime('%H:%M:%S')} - GOL! Skor {score_tracker.score[0]} - {score_tracker.score[1]} "
            f"(menit {score_tracker.clock or '?:??'})",
            flush=True,
        )
    if debug_dir is not None:
        diffs = "acuan belum siap" if detector.last_diffs is None else " / ".join(f"{d:.3f}" for d in detector.last_diffs)
        save_debug_crop(debug_dir, "skor", score_rgb, f"beda={diffs} skor={detector.score}")


def run_stream_monitor(
    source, qualities, fps, window_sec, log_arg, score_area, clock_area, start_score=(0, 0), debug_ocr=False,
):
    try:
        media_url, selected_quality, is_live = resolve_video_source(source, qualities)
    except Exception as error:
        raise SystemExit(f"Gagal membuka sumber video. ({error})")

    enable_dpi_awareness()
    root = tk.Tk()
    root.title(f"Pemantau Gerakan Video - {source} ({selected_quality})")
    info = tk.Label(root, text=f"Sumber: {source} [{selected_quality}]", font=("Segoe UI", 10, "bold"))
    info.pack(padx=12, pady=(8, 0))
    score_tracker = ScoreTracker()
    detector = ScoreChangeDetector(start_score)
    score_bar = tk.Frame(root)
    score_bar.pack(padx=12, pady=(4, 0))
    score_label = StableLabel(score_bar, text=score_tracker.status_text(), font=("Segoe UI", 12, "bold"))
    score_label.pack(side="left")

    def reset_score():
        score_tracker.reset()
        detector.reset()
        players[0].reset_stats()
        score_label.config(text=score_tracker.status_text())

    tk.Button(score_bar, text="Reset Skor (R)", command=reset_score).pack(side="left", padx=(10, 0))
    tempo_label = tk.Label(root, text="Tempo: Menghitung...", font=("Segoe UI", 11, "bold"), fg="#555555")
    tempo_label.pack(padx=12, pady=(4, 0))
    pattern_label = tk.Label(root, text="Pola: Mengumpulkan data...", font=("Segoe UI", 10, "bold"), fg="#555555")
    pattern_label.pack(padx=12, pady=(2, 0))
    advice_label = tk.Label(root, text="Potensi Gol: Mengumpulkan data...", font=("Segoe UI", 10, "bold"), fg="#555555")
    advice_label.pack(padx=12, pady=(2, 0))
    short_report = StableLabel(root,font=("Segoe UI",11,"bold"),fg="#075c65",wraplength=625,height=6)
    short_report.pack(pady=4)
    def show_report(history,seconds,minute=""):
        text = f"Laporan 15 detik | Berikutnya {seconds:02d} d"
        if history:
            r = history[0]
            text += (f"\n{r['waktu']} | {r['tempo_teks']} | {r['pola']}\n"
                     f"{r['kesimpulan']} {r['gelombang']} | {r['dasar']} | Keyakinan: {r['keyakinan']}")
        short_report.config(text=text+("\n"+minute if minute else ""))
    players = add_player_panel(root,board=score_tracker)
    players[0].enable_body_tracking()
    status = tk.Label(root, text="Menghubungkan ke stream... Tekan Q untuk berhenti.")
    status.pack(padx=12, pady=(2, 8))
    preview = tk.Label(root)
    preview.pack()

    def on_key(event):
        key = event.keysym.lower()
        if key == "q":
            root.destroy()
        elif key == "r":
            reset_score()

    root.bind("<KeyPress>", on_key)

    tesseract = find_tesseract()
    if not tesseract:
        print("Tesseract OCR tidak ditemukan; menit tidak dibaca (skor tetap dipantau dari perubahan gambar).", flush=True)
    debug_dir = None
    if debug_ocr:
        debug_dir = AREA_PATH.parent / "rekaman" / "debug_ocr"
        debug_dir.mkdir(parents=True, exist_ok=True)
        print(f"Crop OCR disimpan ke: {debug_dir}", flush=True)
    previous = None
    previous_pitch = None
    was_large = False
    last_analysis = 0.0
    last_ocr = 0.0
    last_score = 0.0
    last_debug = {"skor": 0.0, "menit": 0.0}
    pending_ocr = None
    frame_interval_ms = max(1, int(1000 / fps))
    ball_overlay = BallOverlay()
    tempo = TempoTracker(window_sec=window_sec)
    analyzer = MatchAnalyzer(window_sec=max(60.0, window_sec * 4))

    with (
        StreamFrameReader(media_url, is_live=is_live, fps=fps, crops=(score_area, clock_area)) as reader,
        AnalysisLogger(log_arg) as logger,
        ThreadPoolExecutor(max_workers=1) as ocr_executor,
    ):
        if logger.path is not None:
            print(f"Log analisis disimpan ke: {logger.path}", flush=True)

        def debug_target(name, now):
            if debug_dir is None or now - last_debug[name] < 10.0:
                return None
            last_debug[name] = now
            return debug_dir

        def update():
            nonlocal previous, previous_pitch, was_large, last_analysis, last_ocr, last_score, pending_ocr
            started = time.perf_counter()
            if pending_ocr is not None and pending_ocr.done():
                try:
                    score_tracker.observe_clock(pending_ocr.result())
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    warn_ocr("menit", error)
                score_label.config(text=score_tracker.status_text())
                pending_ocr = None

            raw = reader.pop_frame()
            if raw is not None:
                raw, (score_crop, clock_crop) = reader.split(raw)
                display = np.frombuffer(raw,dtype=np.uint8).reshape(reader.height,reader.width,3).copy()
                draw_ball(display,players[0],time.monotonic(),overlay_state=ball_overlay)
                show_frame(preview,display)
                now = time.monotonic()
                if now - last_score >= 1.0:
                    last_score = now
                    update_score(detector, score_tracker, score_crop, debug_target("skor", now))
                    score_label.config(text=score_tracker.status_text())
                if tesseract and pending_ocr is None and now - last_ocr >= 2.0:
                    last_ocr = now
                    pending_ocr = ocr_executor.submit(read_clock, tesseract, clock_crop.copy(), debug_target("menit", now))
                if now - last_analysis >= 0.2:
                    last_analysis = now
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((reader.height, reader.width, 3))
                    current = blurred_gray(frame, is_rgb=True)
                    curr_pitch, scale_x, scale_y = pitch_gray(frame, is_rgb=True)
                    if previous is not None and previous_pitch is not None:
                        score = motion_score(previous, current)
                        pan_px, pan_dx, player_motion, peak = estimate_camera_and_player_motion(
                            previous_pitch, curr_pitch, scale_x, scale_y
                        )
                        label, color = motion_status(score)
                        status.config(text=f"{label} ({score:.1f}%)", fg=color)
                        update_analysis_labels(
                            tempo, analyzer, tempo_label, pattern_label, advice_label,
                            score, pan_px, pan_dx, player_motion, peak,
                            logger=logger, score_tracker=score_tracker, players=players, rgb=frame,
                        )
                        if score > 18.0 and not was_large:
                            debug_print(f"{time.strftime('%H:%M:%S')} - {label} ({score:.1f}%)", flush=True)
                        was_large = score > 18.0
                    else:
                        status.config(text="Stream terhubung. Memantau gerakan...", fg="#146b31")
                    previous = current
                    previous_pitch = curr_pitch
            elif reader.ended:
                clock.active = False
                clock.tick(time.monotonic())
                msg = f"Stream terputus ({reader.error})." if reader.error else "Stream/video selesai."
                status.config(text=f"{msg} Tekan Q untuk keluar.", fg="#a81818")
                return
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            root.after(max(1, frame_interval_ms - elapsed_ms), update)

        clock = ReportClock(players[0],tempo,logger,time.monotonic(),score_tracker)
        clock.run(root,show_report)
        root.after(0, update)
        root.mainloop()


DEFAULT_SCORE_AREA = (0.160, 0.056, 0.212, 0.100)
DEFAULT_CLOCK_AREA = (0.308, 0.056, 0.360, 0.100)


def stream_setup(source, score_area, clock_area):
    url = urlsplit(source)
    host = (url.hostname or "").removeprefix("www.")
    channel = f"{host}/{url.path.strip('/')}"
    if host == "twitch.tv":
        channel = channel.lower()
    path = AREA_PATH.with_name("area_stream.json")
    try:
        profiles = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        profiles = {}
    profile = profiles.get(channel, {})

    def select(key, override, fallback):
        if override is not None:
            return override, "manual"
        if key in profile:
            return parse_area_fraction(",".join(map(str, profile[key]))), "tersimpan"
        return fallback, "bawaan (belum dikalibrasi)"

    score, score_origin = select("skor", score_area, DEFAULT_SCORE_AREA)
    clock, clock_origin = select("menit", clock_area, DEFAULT_CLOCK_AREA)
    return channel, score, clock, f"Area skor: {score_origin}. Area menit: {clock_origin}."


def confirm_stream_score(channel, areas, initial):
    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    value = f"{initial[0]}-{initial[1]}"
    try:
        while True:
            value = simpledialog.askstring(
                "Konfirmasi sebelum memantau",
                f"Channel: {channel}\n{areas}\n\nSkor yang tampil sekarang (Home-Away):",
                initialvalue=value, parent=root,
            )
            if value is None:
                return None
            try:
                return parse_score(value)
            except argparse.ArgumentTypeError as error:
                messagebox.showerror("Skor tidak valid", str(error), parent=root)
    finally:
        root.destroy()


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="replace")        # a terminal or file without the marks of the five points must not stop the monitor
    global DEBUG_ANALYSIS
    parser = argparse.ArgumentParser(description="Pemantau gerakan video dari layar, URL stream, atau file video.")
    parser.add_argument("--url", "--sumber", dest="source", help="URL stream (mis. Twitch) atau path file video.")
    parser.add_argument(
        "--kualitas",
        default="480p,480p30,360p,360p30,720p,720p30,best",
        help="Prioritas kualitas stream (dipisah koma).",
    )
    parser.add_argument("--fps", type=int, default=25, help="FPS pemutaran untuk mode --url/--sumber (default: 25).")
    parser.add_argument(
        "--jendela",
        type=float,
        default=30.0,
        help="Durasi jendela penilaian tempo dalam detik (default: 30).",
    )
    parser.add_argument(
        "--log",
        default="auto",
        help="File CSV untuk catatan analisis. Tanpa pilihan ini catatan disimpan otomatis di folder rekaman/.",
    )
    parser.add_argument("--tanpa-log",dest="log",action="store_const",const=None,default="auto",
                        help="Jangan simpan catatan, ringkasan, dan rekap laga.")
    parser.add_argument(
        "--area-skor",
        type=parse_area_fraction,
        help="Letak skor pada frame stream, pecahan x1,y1,x2,y2 (default: 0.160,0.056,0.212,0.100).",
    )
    parser.add_argument(
        "--area-menit",
        type=parse_area_fraction,
        help="Letak menit pada frame stream, pecahan x1,y1,x2,y2 (default: 0.308,0.056,0.360,0.100).",
    )
    parser.add_argument(
        "--skor-awal",
        type=parse_score,
        default=(0, 0),
        help="Skor saat pemantauan dimulai, format HOME-AWAY (default: 0-0). Gol berikutnya dihitung dari perubahan gambar skor.",
    )
    parser.add_argument(
        "--debug-ocr",
        action="store_true",
        help="Simpan crop skor/menit, nilai beda gambar skor, dan teks OCR menit ke rekaman/debug_ocr/ tiap 10 detik.",
    )
    parser.add_argument("--debug-analisis",action="store_true",help="Tampilkan perubahan visual, kamera dan tempo mentah.")
    parser.add_argument("--rekam",action="store_true",
                        help="Mode layar: simpan gambar permainan ke rekaman/latihan/ sebagai bahan latihan pengenal bola.")
    parser.add_argument("--rekam-saba",action="store_true",
                        help="Simpan gambar hanya saat rating SABA aktif, tanpa audio.")
    args = parser.parse_args()
    if args.rekam_saba and (args.source or args.rekam):
        parser.error("--rekam-saba hanya untuk mode layar tanpa --rekam.")
    if args.rekam and args.source:
        parser.error("--rekam hanya untuk mode layar, tanpa --sumber.")
    DEBUG_ANALYSIS = args.debug_analisis
    if args.fps < 1 or args.jendela < 5:
        parser.error("FPS minimal 1 dan jendela tempo minimal 5 detik.")
    if args.source:
        score_area = args.area_skor or DEFAULT_SCORE_AREA
        clock_area = args.area_menit or DEFAULT_CLOCK_AREA
        initial = args.skor_awal
        if args.source.startswith(("https://", "http://")):
            try:
                channel, score_area, clock_area, origins = stream_setup(args.source, args.area_skor, args.area_menit)
            except (OSError, ValueError, TypeError, AttributeError, argparse.ArgumentTypeError) as error:
                parser.error(f"Gagal memuat area stream: {error}")
            initial = confirm_stream_score(channel, origins, initial)
            if initial is None:
                return
        run_stream_monitor(
            args.source, args.kualitas, args.fps, args.jendela, args.log,
            score_area, clock_area, initial, args.debug_ocr,
        )
        return

    try:
        area = load_area(AREA_PATH)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"Area video belum tersedia atau tidak valid. Jalankan pilih_area_video.py. ({error})")

    enable_dpi_awareness()
    root = tk.Tk()
    from dashboard import Dashboard, button
    details = tk.Toplevel(root)
    details.title("Detail pengukuran")
    details.withdraw()
    details.protocol("WM_DELETE_WINDOW", details.withdraw)
    details.geometry("+24+70")
    dashboard = Dashboard(root, area, details)

    counts = ShotCounts()
    shot_status_text = "Menunggu angka statistik yang konsisten."
    header = tk.Frame(details)
    header.pack(padx=12, pady=(8, 0))
    shots = tk.Label(header, text="Tepat sasaran   Home —   Away —", font=("Segoe UI", 14, "bold"))
    shots.pack(side="left")
    shot_status = tk.Label(details)
    shot_status.pack(padx=12)
    score_tracker = ScoreTracker()
    detector = ScoreChangeDetector(args.skor_awal)
    profile = load_profile()
    finder = LayoutFinder()
    board_areas = {}
    for key, path in SCOREBOARD_PATHS.items():
        try:
            board_areas[key] = load_area(path)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    if profile:
        board_areas.clear()
    score_label = StableLabel(details, text=score_tracker.status_text(), font=("Segoe UI", 12, "bold"))
    score_label.pack(padx=12, pady=(4, 0))

    def reset_shots():
        nonlocal shot_status_text,reader,pending_board
        reader = BoardReader(tesseract)
        pending_board = None
        counts.reset()
        score_tracker.reset()
        score_tracker.official.forget()
        detector.reset()
        players[0].reset_stats()
        memory.forget()
        score_label.config(text=score_tracker.status_text())
        shots.config(text="Tepat sasaran   Home —   Away —")
        shot_status_text = "Angka statistik direset. Menunggu pembacaan baru."
        shot_status.config(text=shot_status_text)

    tk.Button(header, text="Reset (R)", command=reset_shots).pack(side="left", padx=(10, 0))
    tesseract = find_tesseract()
    reader = BoardReader(tesseract)
    if not tesseract:
        print("Tesseract OCR tidak ditemukan; gunakan area skor manual.",flush=True)
    else:
        print("OCR papan skor:", "profil tersimpan" if profile else f"otomatis ({len(finder.profiles)} tata letak)",flush=True)
    stat_areas = None
    try:
        stat_areas = [load_area(STAT_PATHS[team]) for team in ("home", "away")]
    except (OSError, ValueError, TypeError, KeyError):
        shot_status.config(text="Pilih angka Home dan Away saat statistik terlihat.")
    if stat_areas and not tesseract:
        shot_status.config(text="Tesseract OCR tidak ditemukan.")
    tempo_label = tk.Label(details, text="Tempo: Menghitung...", font=("Segoe UI", 11, "bold"), fg="#555555")
    tempo_label.pack(padx=12, pady=(4, 0))
    pattern_label = tk.Label(details, text="Pola: Mengumpulkan data...", font=("Segoe UI", 10, "bold"), fg="#555555")
    pattern_label.pack(padx=12, pady=(2, 0))
    advice_label = tk.Label(details, text="Potensi Gol: Mengumpulkan data...", font=("Segoe UI", 10, "bold"), fg="#555555")
    advice_label.pack(padx=12, pady=(2, 0))
    players = add_player_panel(root, dashboard,score_tracker)
    status = tk.Label(details)
    status.pack(pady=5)
    for widget in details.winfo_children():
        if isinstance(widget, tk.Label):
            widget.config(wraplength=580)
    players[1].config(wraplength=580)
    if not stat_areas:
        shots.pack_forget()
        shot_status.pack_forget()

    def on_key(event):
        key = event.keysym.lower()
        if key == "q":
            root.destroy()
        elif key == "r":
            reset_shots()

    root.bind("<KeyPress>", on_key)
    previous = None
    previous_pitch = None
    was_large = False
    place = board_place = None
    tempo = TempoTracker(window_sec=args.jendela)
    analyzer = MatchAnalyzer(window_sec=max(60.0, args.jendela * 4))

    full_speed()
    if args.rekam or args.rekam_saba:
        from rekam_latihan import TrainingRecorder
        saving = TrainingRecorder(saba_only=args.rekam_saba)
        print(f"Perekam latihan aktif: {saving.folder}",flush=True)
    else:
        saving = nullcontext()
    from saba_rating import ExtraAnalysis
    with (mss.MSS() as capture, ThreadPoolExecutor(max_workers=1) as executor,
          ExtraAnalysis() as extra_analysis,
          ThreadPoolExecutor(max_workers=1) as name_reader, AnalysisLogger(args.log) as logger,
          saving as recorder):
        source = VideoSource(capture,area)
        if recorder and not args.rekam_saba:
            from rekam_suara import SoundRecorder
            recorder.sound = SoundRecorder(source.program,lambda:recorder.place)
        players[0].enable_names(tesseract,name_reader)
        official = dashboard.official = score_tracker.official
        official.executable = tesseract
        memory = MatchMemory(logger.path.parent if logger.path else None)
        dashboard.rating_folder = logger.path.parent if logger.path else None
        if logger.path:
            score_tracker.recap = logger.path.parent
        players[0].remember = lambda itself=False:memory.recall(players[0],score_tracker,time.monotonic(),itself)
        clock = ReportClock(players[0],tempo,logger,time.monotonic(),score_tracker)
        clock.run(root,dashboard.show_report)

        def open_summary():
            page = logger.write_summary()
            if page and hasattr(os,"startfile"):
                os.startfile(page)
            elif not page:
                dashboard.hint.config(text="Ringkasan belum tersedia. Tunggu laporan 15 detik pertama.")

        if logger.path is not None:
            button(dashboard.controls,"Ringkasan",open_summary)
        pending = None

        def poll_shots():
            nonlocal pending, shot_status_text
            if pending is not None:
                if not pending.done():
                    root.after(100, poll_shots)
                    return
                try:
                    values = pending.result()
                except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                    counts.observe((None, None))
                    shot_status_text = f"OCR gagal membaca angka ({type(error).__name__})."
                else:
                    if counts.observe(values):
                        home, away = values
                        shots.config(text=f"Tepat sasaran   Home {home}   Away {away}")
                        shot_status_text = f"Diperbarui {counts.updated_at}"
                    elif counts.last is not None:
                        shot_status_text = f"Terakhir terbaca {counts.updated_at}"
                    else:
                        shot_status_text = "Menunggu angka statistik yang konsisten."
                pending = None
            shot_status.config(text=shot_status_text)
            try:
                images = [np.asarray(source.grab(region)) for region in stat_areas]
            except mss.ScreenShotError:
                counts.observe((None, None))
                shot_status_text = "Area statistik tidak dapat ditangkap."
            else:
                pending = executor.submit(lambda: tuple(read_count(tesseract, image) for image in images))
            root.after(600, poll_shots)

        pending_board = None
        last_clock_ocr = 0.0

        first_half_seen = False
        goals = GoalWatch(score_tracker)
        signals,attempts,passes = SignalWatch(),ShotWatch(),PassWatch()

        def poll_board():
            nonlocal first_half_seen, pending_board, last_clock_ocr,board_place,tempo,analyzer,reader,pending,previous,previous_pitch
            if pending_board is not None and pending_board.done():
                try:
                    values,kit_teams,order = pending_board.result()
                    if not profile:
                        layout = finder.name
                        values = finder.accept(values)
                        if finder.name!=layout:
                            reader = BoardReader(tesseract)
                    players[0].scene.clock_seen(values.get("menit"),last_clock_ocr)
                    if "menit" in board_areas:
                        score_tracker.observe_clock(values.pop("legacy",None))
                    if score_tracker.observe_board(values,last_clock_ocr):
                        now = time.monotonic()
                        counts.reset()
                        detector.reset(score_tracker.score or (0,0))
                        pending = None
                        shots.config(text="Tepat sasaran   Home —   Away —")
                        previous = previous_pitch = None
                        reader = BoardReader(tesseract)
                        tempo = TempoTracker(window_sec=args.jendela)
                        analyzer = MatchAnalyzer(window_sec=max(60.0,args.jendela*4))
                        clock.next_match(tempo,now)
                        print(f"Laga {logger.match_number} terdeteksi: {score_tracker.board_text()}",flush=True)
                    elif not players[0].paused:
                        score_tracker.observe_kits(kit_teams,*order)
                except (OSError, subprocess.SubprocessError, ValueError) as error:
                    warn_ocr("papan skor", error)
                pending_board = None
            now = time.monotonic()
            try:
                crops = {key: np.asarray(source.grab(region))[:, :, 2::-1] for key, region in board_areas.items()}
            except mss.ScreenShotError:
                crops = {}
            if "skor" in crops:
                update_score(detector, score_tracker, crops["skor"])
            again = .5 if score_tracker.goal_seen_once(now) else 1.25
            if tesseract and pending_board is None and now-last_clock_ocr>=again and not dashboard.blocked:
                last_clock_ocr = now
                kit_teams = players[0].tracker.teams
                order = None,False
                last_seconds,last_score = score_tracker._clock_seconds,score_tracker.score
                waited = now-score_tracker.clock_seen if score_tracker.clock_seen is not None else 0.
                here = tuple(area[k] for k in ("left","top","width","height"))
                if board_place is not None and here!=board_place:
                    finder.moved()
                board_place = here
                try:
                    frame = np.asarray(source.grab(area))[:,:,2::-1]
                    regions = board_crops(frame,profile) if profile else finder.find(frame)
                    if regions:
                        order = kit_reading(frame,profile or finder.lock,kit_teams,None if profile else finder.name)
                except mss.ScreenShotError:
                    regions = {}
                if "skor" in board_areas:
                    regions.pop("skor_1",None)
                    regions.pop("skor_2",None)
                if "menit" in board_areas:
                    regions.pop("menit",None)
                # Below, this function reuses the name order before the reading is done.
                kits = kit_teams,order
                def read_regions():
                    nonlocal reader
                    found = regions
                    if regions and not profile and "menit" in regions:
                        layout = finder.name
                        found = finder.probe(frame,regions,reader.read_time)
                        if finder.name!=layout:
                            reader = BoardReader(tesseract)
                            found = {k:v for k,v in found.items() if k in regions}
                    values = reader.read(found,now,last_seconds,last_score,waited)
                    if "menit" in crops:
                        values["legacy"] = read_clock(tesseract,crops["menit"])
                    return values,*kits
                if regions or "menit" in crops:
                    pending_board = executor.submit(read_regions)
            goal = goals.poll(players[0],now)
            if goal:
                print(f"{time.strftime('%H:%M:%S')}  {goal_text(goal)}",flush=True)
                try:
                    logger.write_goal(goal)
                except OSError as error:
                    print(f"Gagal menyimpan catatan gol: {error}",flush=True)
            signals.poll(players[0],score_tracker,goal,now,logger.match_number)
            logger.write_signals(signals)
            attempts.poll(players[0],score_tracker,goal,now,logger.match_number)
            logger.write_signals(attempts,"tembakan",SHOT_FIELDS)
            passes.poll(players[0],score_tracker,now,logger.match_number)
            logger.write_signals(passes,"bola_hilang",PASS_FIELDS)
            logger.write_trail(players[0],now)
            score_tracker.expire_clock(now,players[0].paused or dashboard.blocked)
            seconds = score_tracker._clock_seconds if score_tracker.clock else None
            if seconds is not None:
                second_half = seconds>=2700
                if second_half and first_half_seen:
                    players[0].tracker.orientation.new_half()
                first_half_seen = not second_half
                players[0].tracker.orientation.clock(seconds,score_tracker.clock_seen)
            score_tracker.observe_sides(players[0],now)
            score_tracker.observe_players(players[0].form,players[0].tracker.teams,now)
            news = official.poll(name_reader)
            gone = score_tracker.check_official(players[0]) if news else []
            news = [name for name in news if name not in gone]
            if news:
                print(f"{time.strftime('%H:%M:%S')}  {official.text(score_tracker.display_names(),news)}",flush=True)
            text = memory.poll(players[0],score_tracker,now)
            if text:
                print(text,flush=True)
            dashboard.order = None
            dashboard.board_names = score_tracker.display_names()
            if score_tracker.score or score_tracker.clock or any(score_tracker.display_names()):
                text = score_tracker.board_text()
                order = dashboard.order = score_tracker.team_order(players[0])
                players[0].form.follow_board(score_tracker.score,order)
                dashboard.names = {}
                if order and all(score_tracker.display_names()) and players[0].tracker.teams:
                    dashboard.names = dict(zip(players[0].tracker.teams[::order],score_tracker.display_names()))
                    text += "  |  "+" / ".join(players[0].tracker.teams[::order])
            else:
                text = "Papan skor belum terbaca"
                dashboard.names = {}            # those of the previous match
            dashboard.board.config(text=text)
            # Only now the names belong to the match on screen.
            queue = players[0].weak.queue
            while queue and players[0].tracker.teams:
                signal = signal_text(*queue.pop(0),[dashboard.named(team) for team in players[0].tracker.teams])
                print(f"{time.strftime('%H:%M:%S')}  SINYAL  {signal}",flush=True)
            score_label.config(text=score_tracker.status_text())
            root.after(250 if pending_board else 500, poll_board)

        cadence = LiveCadence()
        queue = NextPicture()

        def update():
            nonlocal previous, previous_pitch, was_large, place
            started = time.perf_counter()
            source.follow()
            if recorder and recorder.extra and (not players[0].form.saba_active
                    or source.problem or not source.settled or source.target is None):
                recorder.extra.clear()
                extra_analysis.clear()
            dashboard.notice = source.notice
            dashboard.covered = source.covered
            if source.problem or (source.target is None and dashboard.overlaps()):
                dashboard.show_problem("ANALISIS BERHENTI SEMENTARA",
                                       source.problem or "Video SABA tertutup. Geser jendela yang menutupinya.")
                dashboard.note.config(text="Gambar di bawah berhenti sampai video terlihat lagi.")
                dashboard.blocked = True
                players[0].observe_blocked(time.monotonic())
                previous = previous_pitch = None
                queue.clear()
                if source.problem and source.covered:
                    try:
                        source.problem = ""
                        source.grab(area)
                    except mss.ScreenShotError:
                        pass
                root.after(300, update)
                return
            if dashboard.blocked:
                dashboard.blocked = False
                dashboard.last_update = -1
                players[0].tracker.previous = None
                players[0].current = None
            try:
                screenshot = source.grab(area)
            except mss.ScreenShotError as error:
                if recorder and recorder.extra:
                    recorder.extra.clear()
                    extra_analysis.clear()
                previous = None
                previous_pitch = None
                queue.clear()
                was_large = False
                status.config(
                    text=f"Tangkapan layar gagal, mencoba ulang... Tekan Q untuk berhenti. ({error})",
                    fg="#a81818",
                )
                # Record a pause, or the reports would blame the match.
                dashboard.blocked = True
                players[0].observe_blocked(time.monotonic())
                dashboard.show_problem("VIDEO TIDAK BISA DIBACA",
                                       "Mencoba lagi. Kalau terus begini, pilih ulang area videonya.")
                root.after(500, update)
                return
            if not source.settled:
                players[0].observe_blocked(time.monotonic())
                previous = previous_pitch = None
                queue.clear()
                root.after(100, update)
                return
            frame_time = None
            now_at = tuple(area[k] for k in ("left","top","width","height"))
            if place is not None and now_at!=place:
                previous = previous_pitch = None
                queue.clear()
                players[0].scene.moved()
            place = now_at
            # One packed RGB buffer for analysis, recorder and preview.
            import cv2
            rgb = cv2.cvtColor(np.asarray(screenshot),cv2.COLOR_BGR2RGB)
            ready = queue.swap(rgb,time.monotonic(),players[0].tracker,not players[0].paused)
            if ready is None:
                root.after(cadence.delay(started,time.perf_counter()),update)
                return
            rgb,taken,players[0].tracker.ahead = ready
            official.observe(rgb,taken,score_tracker.shown_clock())
            current = blurred_gray(rgb,True)
            curr_pitch, scale_x, scale_y = pitch_gray(rgb,True)
            if previous is not None and previous.shape!=current.shape:
                # The video area was just moved to the real frame.
                previous = previous_pitch = None
            if previous is not None and previous_pitch is not None:
                score = motion_score(previous, current)
                pan_px, pan_dx, player_motion, peak = estimate_camera_and_player_motion(
                    previous_pitch, curr_pitch, scale_x, scale_y
                )
                label, color = motion_status(score)
                status.config(text=f"{label} ({score:.1f}%)", fg=color)
                frame_time = update_analysis_labels(
                    tempo, analyzer, tempo_label, pattern_label, advice_label,
                    score, pan_px, pan_dx, player_motion, peak,
                    logger=logger, score_tracker=score_tracker, players=players,
                    rgb=rgb, paced=True, now=taken,
                )
                if recorder:
                    extras = recorder.observe(rgb,frame_time,players[0],logger.match_number,
                                              score_tracker.clock,"-".join(map(str,score_tracker.score or ())),source=source)
                    if extras is not None and players[0].form.saba_active:
                        extra_analysis.observe(players[0],frame_time,rgb,extras)
                    else:
                        extra_analysis.clear()
                if score > 18.0 and not was_large:
                    debug_print(f"{time.strftime('%H:%M:%S')} - {label} ({score:.1f}%)", flush=True)
                was_large = score > 18.0
            previous = current
            previous_pitch = curr_pitch
            dashboard.draw(rgb, tempo, now=frame_time)
            interval = players[0].live_interval(time.monotonic())
            root.after(cadence.delay(started,time.perf_counter(),interval),update)

        root.after(0, update)
        if stat_areas and tesseract:
            root.after(0, poll_shots)
        if board_areas or tesseract:
            root.after(0, poll_board)
        root.mainloop()
        memory.save(players[0],score_tracker,time.monotonic())
        logger.write_trail(players[0],time.monotonic(),True)


if __name__ == "__main__":
    main()
