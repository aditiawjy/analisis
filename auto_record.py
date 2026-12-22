import argparse
import csv
import json
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import mss
import numpy as np

from analisis_video import analyze, pitch_visible
from evaluasi import Evaluation
from histori import COLUMNS, save_report
from monitor_video import (
    MatchAnalyzer, PitchActivity, ScoreTracker, TempoTracker, estimate_camera_and_player_motion,
    find_tesseract, motion_score, pitch_gray, read_stream_scoreboard,
)
from pilih_area_video import AREA_PATH, enable_dpi_awareness, main as select_area
from radar import GoalApproach, TeamEvents, jersey_groups, BallTracker, Pressure, detect_pitch, detect_radar
from rekam_pertandingan import build_ffmpeg_command, load_area


def on_pitch(frame):
    return pitch_visible(np.asarray(frame)[:, :, 2::-1])


def wait_for_pitch(screen, area):
    print("Menunggu lapangan terlihat. Tekan Ctrl+C untuk keluar.", flush=True)
    consecutive = 0
    while consecutive < 3:
        consecutive = consecutive + 1 if on_pitch(screen.grab(area)) else 0
        if consecutive < 3:
            time.sleep(0.3)


class MatchBoard:
    def __init__(self):
        self.number = 1
        self.tracker = ScoreTracker()
        self.restart = []
        self.last_read = -100
        self.last_clock = -100
        self.recovery = None
        self.lower_reads = []

    def observe(self, score, clock, elapsed):
        old = self.tracker.clock
        early = clock and int(clock.split(":")[0]) < 10
        if old and int(old.split(":")[0]) >= 45 and early:
            self.lower_reads.clear()
            self.recovery = None
            if score != (0, 0):
                self.restart.clear()
                return
            if self.restart and (clock < self.restart[-1] or elapsed - self.last_restart > 6):
                self.restart.clear()
            self.restart.append(clock)
            self.last_restart = elapsed
            if len(self.restart) < 3 or clock == self.restart[0]:
                self.restart = self.restart[-2:]
                return
            self.number += 1
            self.tracker.reset()
            self.tracker.score = score
            self.tracker.clock = clock
            self.restart.clear()
            self.last_read = self.last_clock = elapsed
            return "Pertandingan baru"
        self.restart.clear()
        if clock and old:
            def seconds(value):
                minutes, sec = map(int, value.split(":"))
                return minutes * 60 + sec
            delta = seconds(clock) - seconds(old)
            if delta < 0 or delta > 60 + 30 * (elapsed - self.last_clock):
                # Recover from an OCR jump only after consistent, advancing reads.
                prior = self.recovery
                self.recovery = (seconds(clock), elapsed)
                if (elapsed - self.last_clock <= 8 or not prior
                        or not 0 < elapsed - prior[1] <= 8
                        or not 0 < seconds(clock) - prior[0] <= 30 * (elapsed - prior[1]) + 5
                        or seconds(clock) // 2700 != seconds(old) // 2700):
                    clock = None
        if clock:
            self.recovery = None
            self.last_clock = elapsed
        previous = self.tracker.score
        if previous and score and any(a < b for a,b in zip(score, previous)):
            if (not clock or not self.lower_reads or self.lower_reads[-1][0] != score
                    or elapsed - self.lower_reads[-1][2] > 6 or clock < self.lower_reads[-1][1]):
                self.lower_reads.clear()
            if clock:
                self.lower_reads.append((score, clock, elapsed))
                self.lower_reads = self.lower_reads[-5:]
            if len(self.lower_reads) == 5 and clock > self.lower_reads[0][1]:
                self.tracker.observe(None, clock, elapsed)
                self.tracker.score = score
                self.last_read = elapsed
                self.lower_reads.clear()
                return "Koreksi skor"
            score = None
        else:
            self.lower_reads.clear()
        if previous and score and sum(score) - sum(previous) > 1 and elapsed - self.last_read < 30:
            score = None
        goal = self.tracker.observe(score, clock, elapsed)
        if score and score == self.tracker.score:
            self.last_read = elapsed
        if goal:
            return "GOL" if sum(score) == sum(previous) + 1 else "Skor diperbarui"

    def fields(self, elapsed):
        score = self.tracker.score if elapsed - self.last_read <= 8 else None
        clock = self.tracker.clock if elapsed - self.last_clock <= 8 else None
        phase_clock = clock
        if not clock and elapsed - self.last_clock <= 25:
            last = self.tracker.clock
            if last and not 40 <= int(last.split(":")[0]) < 46:
                phase_clock = last
        minute = int(phase_clock.split(":")[0]) if phase_clock else None
        phase = "" if minute is None else ("Babak 1" if minute < 45 else "Babak 2" if minute < 90 else "90+")
        return self.number, (f"{score[0]}-{score[1]}" if score else ""), clock or "", phase


class LiveAnalysis:
    def __init__(self, path, ocr_worker, channel=None, yolo=None, hybrid=False, football=False):
        self.football = football
        self.hybrid = hybrid
        self.yolo = yolo
        self.channel = channel
        self.on_report = None
        self.on_cue = None
        self.report_interval = 5.0
        self.source_id = None
        self.path = path
        self.board = MatchBoard()
        self.pressure = Pressure()
        self.activity = PitchActivity()
        self.last_frame = None
        self.ball_tracker = BallTracker()
        self.approach = GoalApproach()
        self.official = ("", "")
        self.sot = ("", "")
        self.sot_source = ""
        self.team_events = TeamEvents()
        self.team_candidate = self.teams = None
        self.clock_candidate = None
        self.next_radar = 0
        self.ocr_worker = ocr_worker
        self.tesseract = find_tesseract()
        if not self.tesseract:
            print("Tesseract tidak ditemukan. Skor dan menit tidak tersedia.")
        self.ocr = None
        self.ocr_time = -2
        self.event = ""
        self.tempo = TempoTracker(30)
        self.match = MatchAnalyzer(120)
        self.previous = None
        self.last_report = -5
        self.next_sample = 0
        self.pending = None
        self.gap = False
        self.failed = False

    def submit(self, worker, frame, elapsed, visible):
        if not visible:
            self.gap = True
            return
        # Skip samples rather than queueing full frames behind a slow analysis.
        if self.failed or elapsed < self.next_sample or (self.pending and not self.pending.done()):
            return
        self.pending = worker.submit(self.process, frame, elapsed, self.gap)
        self.gap = False
        self.next_sample = elapsed + 0.1

    def process(self, frame, elapsed, gap):
        try:
            self.analyze_frame(frame, elapsed, gap)
        except Exception as error:
            self.failed = True
            print(f"Analisis live berhenti, rekaman berlanjut: {error}", flush=True)

    def analyze_frame(self, frame, elapsed, gap):
        if self.ocr and self.ocr.done():
            try:
                result = self.ocr.result()
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                print(f"OCR gagal: {error}", flush=True)
                result = (None, None, None)
            self.ocr = None
            if not gap and elapsed - self.ocr_time <= 8:
                score, clock, teams = result
                # A changed OCR spelling is not a new match.
                if teams and teams == self.team_candidate and not self.teams:
                    self.teams = teams
                    self.team_events = TeamEvents(teams)
                self.team_candidate = teams
                if clock:
                    minute, second = map(int, clock.split(":"))
                    seconds = minute * 60 + second
                    previous_clock = self.clock_candidate
                    self.clock_candidate = (seconds, self.ocr_time)
                    trusted = self.board.tracker.clock
                    age = self.ocr_time - self.board.last_clock
                    if trusted:
                        m, s = map(int, trusted.split(":"))
                    consistent = trusted and age <= 8 and 0 <= seconds - (60*m+s) <= 30*age+5
                    if not consistent and (not previous_clock or not 0 <= seconds - previous_clock[0]
                            <= 30 * (self.ocr_time - previous_clock[1]) + 5):
                        clock = None
                event = self.board.observe(score, clock, self.ocr_time)
                if event:
                    self.event = event
                    if event == "GOL":
                        self.pressure.goals.append(elapsed)
                    print(f"{event}: {self.board.fields(elapsed)[1]}", flush=True)
                    if event == "Pertandingan baru":
                        self.approach = GoalApproach()
                        self.official = ("", "")
                        self.sot = ("", "")
                        self.sot_source = ""
                        self.team_events = TeamEvents()
                        self.teams = self.team_candidate = None
                        self.pressure = Pressure()
                        self.tempo = TempoTracker(30)
                        self.match = MatchAnalyzer(120)
                        self.previous = None
        if self.tesseract and not self.ocr and elapsed - self.ocr_time >= 2:
            self.ocr_time = elapsed
            rgb = np.asarray(frame)[:, :, 2::-1]
            self.ocr = self.ocr_worker.submit(read_stream_scoreboard, self.tesseract, rgb, True)
        current, sx, sy = pitch_gray(frame)
        previous, self.previous = self.previous, current
        if previous is None:
            print(f"Analisis live: {self.path}", flush=True)
        last, self.last_frame = self.last_frame, elapsed
        if previous is None or gap or last is None or elapsed - last > 1:
            self.approach.anchor = None
            self.team_events.reset_track()
            self.activity = PitchActivity()
            self.ball_tracker = BallTracker()
            self.tempo = TempoTracker(30)
            self.match = MatchAnalyzer(120)
            self.pressure.observe(elapsed, None)
            return
        score = motion_score(previous, current)
        pan, dx, motion, peak = estimate_camera_and_player_motion(previous, current, sx, sy)
        was_frozen = self.activity.frozen
        frozen = self.activity.stalled(previous, current, elapsed)
        report = bool(self.event) or elapsed - self.last_report >= self.report_interval or frozen != was_frozen
        radar = None
        candidate = net = None
        if frozen:
            self.approach.anchor = None
            self.team_events.reset_track()
            self.ball_tracker = BallTracker()
            self.pressure.observe(elapsed, None)
            tempo, match = ("TERPUTUS",), ("",)
            detail = "Gambar diam >= 2 detik, kemungkinan buffering"
        else:
            if was_frozen:
                self.tempo = TempoTracker(30)
                self.match = MatchAnalyzer(120)
                score = pan = dx = motion = 0
                peak = 1
            tempo = self.tempo.observe(score, pan, motion, peak, now=elapsed)
            match = self.match.observe(score, pan, dx, motion, peak, now=elapsed)
            # A weak phase peak alone is common on grass and does not imply a cut.
            cut = score > 32 and peak < .08
            if report or elapsed >= self.next_radar or cut:
                rgb = np.asarray(frame)[:, :, 2::-1]
                radar = detect_radar(rgb)
                self.pressure.observe(elapsed, radar, gap=cut)
                self.next_radar = elapsed + .25
                if radar or cut:
                    if cut or not self.football:
                        self.approach.anchor = None
                    self.team_events.reset_track()
                    self.ball_tracker = BallTracker()
                if radar:
                    if self.football and not cut:
                        players, balls = self.yolo.candidates(rgb)
                        _, _, goal = detect_pitch(rgb, None, elapsed, players, balls)
                        flight = self.approach.observe(elapsed, balls, goal)
                        self.approach.count(elapsed, False, flight)
                    self.activity.samples.clear()
                    detail = f"Penanda {len(radar[0])}/{len(radar[1])} | Bola: {radar[3] or '?'}"
                else:
                    tracker = self.ball_tracker if not cut else None
                    if self.football:
                        players, detections = self.yolo.candidates(rgb)
                        _, candidate, net = detect_pitch(rgb, tracker, elapsed, players, detections)
                    elif self.hybrid:
                        players, _ = self.yolo.detect(rgb)
                        _, candidate, net = detect_pitch(rgb, tracker, elapsed, player_points=players)
                    elif self.yolo is None:
                        players, candidate, net = detect_pitch(rgb, tracker, elapsed)
                    else:
                        _, _, net = detect_pitch(rgb)
                        players, balls = self.yolo.detect(rgb)
                        candidate = tracker.observe(elapsed, balls) if tracker else None
                    if not cut:
                        groups = jersey_groups(rgb, players)
                        phase = self.board.fields(elapsed)[3]
                        half = {"Babak 1": 1, "Babak 2": 2, "90+": 2}.get(phase)
                        before = {k: tuple(v) for k,v in self.team_events.counts.items()}
                        prior_sot = self.team_events.sot_candidates.copy()
                        evidence = None
                        if self.football and candidate is None and len(detections) == 1:
                            confidence, point = detections[0]
                            if confidence >= .6:
                                evidence = point
                        self.team_events.observe(elapsed, groups, candidate, net, self.teams, half,
                                                 foot_hint=evidence, stable_view=peak >= .08 and pan <= 12)
                        cues = [(side, name, candidate) for side, totals in self.team_events.counts.items()
                                for i, name in enumerate(("serangan", "tembakan")) if totals[i] > before[side][i]]
                        if self.football:
                            approach = self.approach.observe(elapsed, detections, net)
                            team_shot = any(name == "tembakan" for _, name, _ in cues)
                            self.approach.count(elapsed, team_shot, approach)
                            if approach and not team_shot:
                                cues.append(("?", "bola cepat menuju gawang", approach))
                        for side, name, point in cues:
                            event_path = self.path.with_suffix(".kejadian.csv")
                            with event_path.open("a", newline="", encoding="utf-8") as output:
                                writer = csv.writer(output)
                                if not output.tell():
                                    writer.writerow(["detik","tim","jam","sisi","kandidat","bola","gawang",
                                                     "sumber_gawang","kandidat_sot"])
                                used = net or self.team_events.used_net
                                source = "terlihat" if net else "posisi terakhir" if used else ""
                                sot = (int(self.team_events.sot_candidates[side] > prior_sot[side])
                                       if name == "tembakan" else "")
                                writer.writerow([round(elapsed,3), self.teams, self.board.fields(elapsed)[2],
                                                 side, name, point, used, source, sot])
                            if self.on_cue:
                                self.on_cue(elapsed, side, name)
                            print(f"[{elapsed:.1f}s] Kandidat {name} {side}", flush=True)
                        self.kit_counts = ", ".join(f"{name} {len(points)}" for name, points in groups.items())
                    speed = pan / max(.02, elapsed - last) if peak >= .08 else 0
                    state = self.activity.observe(elapsed, players, candidate, cut, speed, net)
                    detail = f"Tanpa radar | {state} | Kandidat pemain: {len(players)}"
                    if self.football:
                        detail += " | Football ONNX"
                    elif self.yolo is not None:
                        detail += " | Hybrid YOLOv8n" if self.hybrid else " | YOLOv8n"
                    if not cut:
                        detail += f" | Kandidat gawang: {net or '?'}"
                        detail += f" | Jersey: {self.kit_counts} | {self.team_events.summary(self.teams)}"
                    if candidate and not cut:
                        detail += f" | Kandidat bola (640x360): {candidate}"
                        detail += f" | Gerak layar: {self.ball_tracker.direction}"
        if not report:
            return
        first = self.last_report < 0
        self.last_report = elapsed
        level = tempo[0] or "Menghitung"
        index = round(tempo[3], 1) if tempo[0] in ("TINGGI", "SEDANG", "LAMBAT") else ""
        pattern = match[0] or "Mengumpulkan data"
        if pattern.startswith("TERBUKA"):
            pattern = "Gerakan intens"
        elif pattern.startswith("ULUR"):
            pattern = "Banyak jeda"
        elif pattern.startswith("KETAT"):
            pattern = "Gerakan stabil"
        if tempo[0] == "TERPUTUS":
            pattern = "Data tidak cukup"
        number, goals, clock, phase = self.board.fields(elapsed)
        metrics = self.pressure.summary(elapsed, bool(goals))
        light, dark, ball, zone = radar or ([], [], None, "")
        if frozen:
            level, pattern = "TERPUTUS", detail
        elif not radar:
            pattern = detail
        if not radar:
            detail = "Tekanan tidak diukur"
            metrics = (*metrics[:-1], "Gambar diam" if frozen else state)
        print(f"[{elapsed:.1f}s] Match {number} {self.teams or ''} | Skor {goals or '?-?'} | {clock or '--:--'} {phase}"
              f" | Tempo: {level} {index} | Pola visual: {pattern} | {detail}", flush=True)
        valid, attack, left, right, back, failed, density, trend, result = metrics
        if radar:
            print(f"Radar 60s: {result} | Momentum: {trend} | Data: {valid}s", flush=True)
        if radar and attack != "":
            print(f"Tekanan: {attack}s | Kotak kiri/kanan: {left}/{right} | Kembali: {back}"
                  f" (tanpa kotak: {failed}) | Penanda dekat bola: {density}", flush=True)
        row = [round(elapsed, 3), level, index, pattern, number, goals, clock, phase, self.event,
               json.dumps(light), json.dumps(dark), *(ball or ("", "")), zone, *metrics]
        extra = {"tim": self.teams or ""}
        extra["total_estimasi"] = self.approach.total if self.approach.measured else ""
        extra["resmi_home"], extra["resmi_away"] = self.official
        extra["sot_home"], extra["sot_away"] = self.sot
        team = self.team_events
        extra["sumber_sot"] = self.sot_source
        for side in ("home", "away"):
            extra["sot_video_"+side] = team.sot_candidates[side] if team.counts[side][1] else ""
        reasons = []
        if not team.visible:
            reasons.append("Tim belum terbaca" if not self.teams else "Periksa jersey")
        if not self.tesseract:
            reasons.append("Tesseract tidak ditemukan")
        if not goals or not clock:
            reasons.append("OCR: " + " / ".join(k for k,v in (("skor",goals),("jam",clock)) if not v) + " kosong")
        if not clock:
            reasons.append("Pakai babak terakhir" if phase else "Serangan dijeda hingga babak terbaca")
        if not candidate:
            reasons.append("Bola belum pasti")
        if not net:
            reasons.append("Gawang belum terlihat")
        if not reasons and not team.side:
            reasons.append("Penguasaan belum pasti")
        if not reasons and not team.observed:
            reasons.append("Menunggu pergerakan bola menuju gawang")
        extra["diagnosis"] = " | ".join(reasons) if not radar else "Radar aktif, statistik jersey dijeda"
        extra["saran"] = team.suggestion()
        extra["profil"] = "" if not team.kit else f"{team.kit[0]}/{team.kit[1]} B1 {'kanan' if team.kit[2] else 'kiri'}"
        for side in ("home", "away"):
            extra["pemain_"+side] = len(team.visible[side]) if side in team.visible else ""
            for i, metric in enumerate(("serangan_", "tembakan_")):
                extra[metric+side] = team.counts[side][i] if side in team.observed else ""
        for key, count in team.samples.items():
            extra["sampel_"+key] = count if sum(team.samples.values()) else ""
            extra["detik_"+key] = round(team.duration[key], 3)
        extra["penguasaan"] = team.side or ""
        with self.path.open("x" if first else "a", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            if first:
                writer.writerow([*COLUMNS, *extra])
            writer.writerow([*row, *extra.values()])
        try:
            video = self.source_id or self.path.name.removesuffix(".live.csv") + ".mp4"
            save_report(self.path.parent / "histori.sqlite3", video, self.channel, row)
        except sqlite3.Error as error:
            print(f"Histori SQLite gagal, laporan tetap di CSV: {error}", flush=True)
        self.event = ""
        if self.on_report:
            self.on_report({**dict(zip(COLUMNS, row)), **extra})


def record_session(screen, area, args):
    video = args.output_dir / datetime.now().strftime("pertandingan_%Y%m%d_%H%M%S_%f.mp4")
    command = build_ffmpeg_command(area, args.fps, video)
    interrupted = False
    print(f"Merekam {video}. Ctrl+C untuk simpan dan keluar.", flush=True)
    with (
        ThreadPoolExecutor(max_workers=1) as ocr_worker,
        ThreadPoolExecutor(max_workers=1) as worker,
        video.with_suffix(".csv").open("x", encoding="utf-8", newline="") as times,
    ):
        live = LiveAnalysis(video.with_suffix(".live.csv"), ocr_worker, args.channel, args.model, args.hybrid, args.football)
        live.on_report = Evaluation(video.with_suffix(".evaluasi.csv")).observe
        writer = csv.writer(times)
        writer.writerow(["frame", "waktu_rekam", "detik_sejak_mulai"])
        with subprocess.Popen(
            command, stdin=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        ) as encoder:
            start = last_seen = time.monotonic()
            count = 0
            try:
                while True:
                    now = time.monotonic()
                    elapsed = now - start
                    if args.durasi and elapsed >= args.durasi:
                        break
                    frame = screen.grab(area)
                    visible = on_pitch(frame)
                    if visible:
                        last_seen = now
                    elif now - last_seen >= args.jeda:
                        print("Lapangan menghilang terlalu lama. Segmen selesai.")
                        break
                    elif not live.gap:
                        print("Lapangan tidak terlihat. Analisis live dijeda.", flush=True)
                    timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                    encoder.stdin.write(frame.bgra)
                    writer.writerow([count, timestamp, f"{elapsed:.3f}"])
                    live.submit(worker, frame, elapsed, visible)
                    count += 1
                    time.sleep(max(0, start + count / args.fps - time.monotonic()))
            except KeyboardInterrupt:
                interrupted = True
            finally:
                encoder.stdin.close()
            if encoder.wait() or not count:
                raise RuntimeError("Gagal menyimpan rekaman.")
    return video, interrupted


def report_result(job):
    try:
        job.result()
    except Exception as error:
        print(f"Analisis gagal. {error}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Rekam dan analisis otomatis ketika lapangan terlihat.")
    parser.add_argument("--area", type=Path, default=AREA_PATH)
    parser.add_argument("--channel", help="Label sumber untuk histori, misalnya ai_rivals_7.")
    parser.add_argument("--pilih", action="store_true", help="Pilih ulang posisi video.")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=AREA_PATH.parent / "rekaman")
    parser.add_argument("--jeda", type=int, default=45, help="Detik tanpa lapangan sebelum segmen ditutup.")
    parser.add_argument("--durasi", type=int, help="Batas detik rekaman untuk satu sesi.")
    parser.add_argument("--sekali", action="store_true", help="Keluar setelah satu segmen.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--football", action="store_true", help="Model khusus sepak bola dengan konfirmasi visual.")
    modes.add_argument("--hybrid", action="store_true", help="Pemain YOLO dan pelacakan bola berbasis gambar.")
    modes.add_argument("--yolo", action="store_true", help="Gunakan YOLOv8n untuk pemain dan bola tanpa radar.")
    args = parser.parse_args()
    args.model = None
    if args.football:
        from detektor_yolo import Football
        args.model = Football()
    elif args.yolo or args.hybrid:
        from detektor_yolo import Yolo
        args.model = Yolo()
    if args.fps < 1 or args.jeda < 1 or (args.durasi is not None and args.durasi < 1):
        parser.error("FPS, jeda, dan durasi harus positif.")
    enable_dpi_awareness()
    if args.pilih or not args.area.exists():
        before = args.area.stat().st_mtime_ns if args.area.exists() else None
        select_area(args.area)
        if not args.area.exists() or args.area.stat().st_mtime_ns == before:
            return
    area = load_area(args.area)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as worker, mss.MSS() as screen:
        while True:
            try:
                wait_for_pitch(screen, area)
            except KeyboardInterrupt:
                break
            video, interrupted = record_session(screen, area, args)
            worker.submit(analyze, video).add_done_callback(report_result)
            if interrupted or args.sekali or args.durasi:
                break


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, mss.ScreenShotError) as error:
        raise SystemExit(f"Perekaman gagal. {error}")
