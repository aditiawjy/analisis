"""Simpan gambar permainan saat monitor berjalan, sebagai bahan latihan pengenal bola."""
import csv
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).with_name("rekaman")/"latihan"
MB = 1024*1024
COLUMNS = ["gambar","waktu","detik","laga","menit","skor","warna_a","warna_b",
           "bola_x","bola_y","bola_terukur","bola_cara"]


class TrainingRecorder:
    """Writes every analysed frame of open play. Saving never delays the analysis."""
    def __init__(self,folder=FOLDER,limit_mb=3000,free_mb=5000):
        self.folder = Path(folder)
        self.limit,self.free = limit_mb*MB,free_mb*MB
        self.stamp = time.strftime("%Y%m%d_%H%M%S")
        self.saved = self.dropped = 0
        self.stopped = ""
        self.last = self.place = self.sound = None
        self.used = sum(p.stat().st_size for p in self.folder.rglob("*") if p.is_file())
        self.jobs = queue.Queue(maxsize=12)
        self.thread = threading.Thread(target=self._write,daemon=True)
        self.thread.start()

    def observe(self,rgb,now,patterns,match=1,clock="",score=""):
        # `last` only moves when the frame was analysed, `paused` covers
        # replays, cuts, menus and frozen video.
        if self.stopped or patterns.paused or patterns.last!=now or self.last==now:
            return
        self.last = now
        ball = getattr(patterns.tracker.body,"ball",None)
        point = getattr(ball,"point",None)
        # The analysis measures on 640x360, the saved picture keeps its own size.
        h,w = rgb.shape[:2]
        x,y = (round(point[0]*w/640,1),round(point[1]*h/360,1)) if point is not None else ("","")
        row = [time.strftime("%H:%M:%S"),f"{now:.3f}",match,clock or "",score or "",
               *(patterns.tracker.teams or ("","")),x,y,
               int(bool(point is not None and ball.measured)),getattr(ball,"method","") if point is not None else ""]
        try:
            # A copy: the capture buffer is reused for the next frame.
            self.jobs.put_nowait((match,np.ascontiguousarray(rgb[:,:,::-1]).copy(),row))
        except queue.Full:
            self.dropped += 1

    def _stop(self,reason):
        self.stopped,self.place = reason,None
        print(f"Perekam latihan berhenti: {reason} Analisis tetap jalan.",flush=True)

    def _write(self):
        index = table = current = None
        try:
            while True:
                job = self.jobs.get()
                if job is None:
                    return
                if self.stopped:
                    continue
                match,image,row = job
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
        if self.sound:
            self.sound.close()
        if self.thread.is_alive():
            self.jobs.put(None)
            self.thread.join(10)
            lost = f", {self.dropped} terlewat" if self.dropped else ""
            print(f"Bahan latihan: {self.saved} gambar disimpan{lost}. Folder: {self.folder}",flush=True)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
