"""Simpan gambar permainan saat monitor berjalan, sebagai bahan latihan pengenal bola."""
import csv
from collections import deque
from copy import copy
import os
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import mss
import numpy as np

FOLDER = Path(__file__).with_name("rekaman")/"latihan"
MB = 1024*1024
COLUMNS = ["gambar","waktu","detik","laga","menit","skor","warna_a","warna_b",
           "bola_x","bola_y","bola_terukur","bola_cara"]
COVERED = .04       # share of the lower part in one plain colour; at most .02 in a match


def size(folder):
    """Bytes in the folder, from its lists alone: opening ten thousands of files takes minutes on a slow disk."""
    with os.scandir(folder) as found:
        return sum(size(e.path) if e.is_dir(follow_symlinks=False) else e.stat(follow_symlinks=False).st_size for e in found)


def covered(image):
    """Whether a menu or another part of the page lies over the video, or beside it.

    Those have large parts in a single colour, which a video never has. Only the
    lower part counts, as the sky at night is plain too.
    """
    low = image[round(.35*len(image)):]
    h,w = low.shape[0]//16*16,low.shape[1]//16*16
    block = np.ones((16,16),np.uint8)
    most,least = (change(low,block,anchor=(0,0))[:h:16,:w:16] for change in (cv2.dilate,cv2.erode))
    return bool(most.size) and float(((most-least).max(axis=2)<=2).mean())>COVERED


class ExtraPictures:
    """Capture between slow analyses. Commit only between two open-play frames."""
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.request = None
        self.pictures = deque(maxlen=25)
        self.worker = threading.Thread(target=self.run,daemon=True)
        self.worker.start()

    def between(self,source,match,now,interval):
        view = copy(source)
        view.area = dict(source.area)
        identity = (match,view.target,view.area,view.offset)
        with self.lock:
            if not self.request or self.request[0]!=identity:
                self.pictures.clear()
            self.request = identity,view,now,interval
            frames = []
            while self.pictures and self.pictures[0][0]<=now:
                frames.append(self.pictures.popleft())
            return frames

    def clear(self):
        with self.lock:
            self.request = None
            self.pictures.clear()

    def run(self):
        due = 0
        with mss.MSS() as capture:
            while not self.stop.is_set():
                with self.lock:
                    request = self.request
                now = time.monotonic()
                if not request or now-request[2] > 1:
                    self.stop.wait(.025)
                    due = 0
                    continue
                identity,view,start,interval = request
                due = max(start+interval,min(due,now+interval))
                if due>now:
                    self.stop.wait(min(.01,due-now))
                    continue
                due = now+interval
                view.capture = capture
                try:
                    if view.target is None or view.desktop.minimized(view.target):
                        continue
                    image = view.grab(view.area)
                    if view.problem:
                        continue
                    frame = time.monotonic(),time.strftime("%H:%M:%S"),cv2.cvtColor(image,cv2.COLOR_BGRA2BGR)
                except (mss.ScreenShotError,OSError,cv2.error):
                    continue
                with self.lock:
                    if self.request and self.request[0]==identity:
                        self.pictures.append(frame)

    def close(self):
        self.stop.set()
        self.worker.join(1)


class TrainingRecorder:
    """Writes every analysed frame of open play. Saving never delays the analysis."""
    def __init__(self,folder=FOLDER,limit_mb=6000,free_mb=10000,saba_only=False):
        self.saba_only = saba_only
        self.extra = None
        self.folder = Path(folder)
        self.limit,self.free = limit_mb*MB,free_mb*MB
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.saved = self.dropped = self.hidden = 0
        self.stopped = ""
        self.last = self.place = self.sound = None
        self.used = size(self.folder) if self.folder.is_dir() else 0
        self.jobs = queue.Queue(maxsize=25 if saba_only else 12)
        self.thread = threading.Thread(target=self._write,daemon=True)
        self.thread.start()

    def observe(self,rgb,now,patterns,match=1,clock="",score="",source=None):
        active = getattr(getattr(patterns,"form",None),"saba_active",False)
        if self.extra and (not active or patterns.paused or self.stopped):
            self.extra.clear()
        if self.saba_only and not active:
            return
        # `last` only moves when the frame was analysed, `paused` covers
        # replays, cuts, menus and frozen video.
        if self.stopped or patterns.paused or patterns.last!=now or self.last==now:
            return
        extras = []
        if active and source is not None:
            if self.extra is None:
                self.extra = ExtraPictures()
            interval = patterns.live_interval(now)
            previous = self.last
            for stamp,wall,bgr in self.extra.between(source,match,now,interval):
                if previous is None or min(stamp-previous,now-stamp)<.5*interval:
                    continue
                row = [wall,f"{stamp:.3f}",match,clock or "",score or "",
                       *(patterns.tracker.teams or ("","")),"","",0,"Tambahan SABA"]
                self.enqueue(match,bgr,row)
                extras.append((stamp,bgr))
                previous = stamp
        self.last = now
        ball = getattr(patterns.tracker.body,"ball",None)
        point = getattr(ball,"point",None)
        # The analysis measures on 640x360, the saved picture keeps its own size.
        h,w = rgb.shape[:2]
        x,y = (round(point[0]*w/640,1),round(point[1]*h/360,1)) if point is not None else ("","")
        row = [time.strftime("%H:%M:%S"),f"{now:.3f}",match,clock or "",score or "",
               *(patterns.tracker.teams or ("","")),x,y,
               int(bool(point is not None and ball.measured)),getattr(ball,"method","") if point is not None else ""]
        self.enqueue(match,cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),row)
        return extras

    def enqueue(self,match,bgr,row):
        try:
            self.jobs.put_nowait((match,bgr,row))
        except queue.Full:
            self.dropped += 1

    def _stop(self,reason):
        self.stopped,self.place = reason,None
        print(f"Perekam latihan berhenti: {reason} Analisis tetap jalan.",flush=True)

    def _clear(self):
        """The pictures without a menu over them; right before and after one it is half transparent."""
        held,menu = None,False
        while (job := self.jobs.get()) is not None:
            if self.stopped:
                continue
            before,menu = menu,covered(job[1])
            if held and not menu:
                yield held
            self.hidden += bool(held and menu)+(before or menu)
            held = None if before or menu else job
        if held:
            yield held

    def _write(self):
        index = table = current = None
        try:
            for match,image,row in self._clear():
                if self.stopped:
                    continue
                try:
                    if self.used>=self.limit:
                        self._stop(f"folder latihan sudah {self.limit//MB} MB.")
                        continue
                    if match!=current:
                        if index:
                            index.close()
                        place = self.folder/f"{self.stamp}_laga{match}"
                        place.mkdir(parents=True,exist_ok=True)
                        fresh = not (place/"daftar.csv").exists()
                        index = (place/"daftar.csv").open("a",newline="",encoding="utf-8")
                        table,current = csv.writer(index),match
                        self.place = place
                        if fresh:
                            table.writerow(COLUMNS)
                    if self.saved%100==0 and shutil.disk_usage(place).free<self.free:
                        self._stop(f"sisa disk kurang dari {self.free//MB} MB.")
                        continue
                    good,data = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,95])
                    if not good:
                        raise OSError("gambar tidak bisa dikemas")
                    name = f"{self.saved+1:06d}.jpg"
                    (place/name).write_bytes(data.tobytes())
                    table.writerow([name,*row])
                    index.flush()
                    self.saved += 1
                    self.used += len(data)
                except (OSError,cv2.error) as error:
                    self._stop(f"gagal menyimpan ({error}).")
        finally:
            if index:
                index.close()

    def close(self):
        if self.extra:
            self.extra.close()
        if self.sound:
            self.sound.close()
        if self.thread.is_alive():
            self.jobs.put(None)
            self.thread.join(10)
            lost = f", {self.dropped} terlewat" if self.dropped else ""
            lost += f", {self.hidden} dilewati karena tertutup menu" if self.hidden else ""
            print(f"Bahan latihan: {self.saved} gambar disimpan{lost}. Folder: {self.folder}",flush=True)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
