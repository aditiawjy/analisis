import csv
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import cv2
import numpy as np

import rekam_latihan
from rekam_latihan import TrainingRecorder


def patterns(now,paused="",point=(100.04,50.0)):
    ball = NS(point=point,measured=point is not None,method="Model")
    return NS(last=now,paused=paused,tracker=NS(teams=("Merah","Putih"),body=NS(ball=ball)))


def rows(folder):
    with next(folder.glob("*/daftar.csv")).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


class RecorderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)/"latihan"
        self.image = np.zeros((90,160,3),np.uint8)
        self.image[::2,:,0],self.image[1::2,:,0] = 190,210       # no part of a video is quite plain
        silent = mock.patch("builtins.print")
        self.print = silent.start()
        self.addCleanup(silent.stop)

    def test_saba_only_records_25_distinct_frames_and_stops_on_reset(self):
        with TrainingRecorder(self.folder,free_mb=0,saba_only=True) as recorder:
            for n in range(27):
                t = n/25
                p = patterns(t)
                p.form = NS(saba_active=0<n<26)
                recorder.observe(self.image,t,p)
                recorder.observe(self.image,t,p)
        self.assertEqual([float(r["detik"]) for r in rows(self.folder)],
                         [n/25 for n in range(1,26)])

    def test_extra_frames_are_ordered_and_have_no_invented_ball(self):
        with TrainingRecorder(self.folder,free_mb=0,saba_only=True) as recorder:
            extra = recorder.extra = mock.Mock()
            extra.between.side_effect = [[],[(1+n/25,"10:10:10",self.image) for n in range(1,6)]]
            for t in (1.,1.2):
                p = patterns(t)
                p.form = NS(saba_active=True)
                p.live_interval = lambda now:.04
                recorder.observe(self.image,t,p,source=object())
            p.form.saba_active = False
            recorder.observe(self.image,1.3,p,source=object())
            extra.clear.assert_called_once()
        data = rows(self.folder)
        self.assertEqual([float(r["detik"]) for r in data],[1+n/25 for n in range(6)])
        for row in data[1:-1]:
            self.assertEqual((row["bola_x"],row["bola_y"],row["bola_terukur"],row["bola_cara"]),
                             ("","","0","Tambahan SABA"))

    def test_open_play_only_and_each_frame_once(self):
        with TrainingRecorder(self.folder,free_mb=0) as recorder:
            recorder.observe(self.image,1.,patterns(1.),1,"74:10","1-2")
            recorder.observe(self.image,1.,patterns(1.),1)
            recorder.observe(self.image,2.,patterns(2.,"Dugaan replay"),1)
            recorder.observe(self.image,3.,patterns(2.5),1)
            recorder.observe(self.image,4.,patterns(4.,point=None),1)
        found = rows(self.folder)
        self.assertEqual([r["detik"] for r in found],["1.000","4.000"])
        self.assertEqual([found[0][k] for k in ("menit","skor","warna_a","bola_x","bola_terukur")],
                         ["74:10","1-2","Merah","25.0","1"])
        self.assertEqual(found[0]["bola_y"],"12.5")
        self.assertEqual((found[1]["bola_x"],found[1]["bola_terukur"]),("","0"))
        self.assertEqual(len(list(self.folder.glob("*/*.jpg"))),2)

    def test_a_menu_over_the_video_is_not_kept(self):
        """Pages of the site opened over the match, and their contents have no place among the pictures."""
        menu,slip,night = self.image.copy(),self.image.copy(),self.image.copy()
        menu[:,110:] = 20,30,45
        slip[60:,40:100] = 20,30,45
        night[:30] = 0
        # While it comes up or goes away the match is still seen through it.
        faint = (.4*self.image+.6*menu).astype(np.uint8)
        self.assertFalse(rekam_latihan.covered(faint))
        with TrainingRecorder(self.folder,free_mb=0) as recorder:
            for now,image in enumerate((self.image,night,faint,menu,slip,faint,night,self.image),1):
                recorder.observe(image,float(now),patterns(float(now)))
        self.assertEqual([r["detik"] for r in rows(self.folder)],["1.000","2.000","7.000","8.000"])
        self.assertEqual((recorder.saved,recorder.hidden),(4,4))
        self.assertIn("4 dilewati",self.print.call_args[0][0])
        self.assertFalse(rekam_latihan.covered(np.zeros((9,9,3),np.uint8)))      # too small to tell

    def test_colours_survive_and_later_changes_do_not(self):
        view = self.image[:,:,::-1][:,:,::-1]
        with TrainingRecorder(self.folder,free_mb=0) as recorder:
            recorder.observe(view,1.,patterns(1.))
            self.image[:] = 0
        saved = cv2.imread(str(next(self.folder.glob("*/*.jpg"))))
        self.assertGreater(saved[...,2].mean(),190)
        self.assertLess(saved[...,0].mean(),10)

    def test_every_match_has_its_own_folder(self):
        with TrainingRecorder(self.folder,free_mb=0) as recorder:
            for now,match in ((1.,1),(2.,2)):
                recorder.observe(self.image,now,patterns(now),match)
        self.assertEqual(sorted(p.name[-5:] for p in self.folder.iterdir()),["laga1","laga2"])

    def test_stops_at_the_size_limit(self):
        old = self.folder/"lama"
        old.mkdir(parents=True)
        (old/"000001.jpg").write_bytes(bytes(2*rekam_latihan.MB))
        with TrainingRecorder(self.folder,limit_mb=1,free_mb=0) as recorder:
            recorder.observe(self.image,1.,patterns(1.))
        self.assertIn("1 MB",recorder.stopped)
        self.assertEqual(recorder.saved,0)
        self.assertTrue((old/"000001.jpg").exists())

    def test_everything_in_the_folder_counts(self):
        with TrainingRecorder(self.folder/"belum ada",free_mb=0) as recorder:
            self.assertEqual(recorder.used,0)
        for name,length in (("a.jpg",10),("lama/b.jpg",20),("lama/lagi/c.wav",30)):
            path = self.folder/"ukur"/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(bytes(length))
        self.assertEqual(rekam_latihan.size(self.folder/"ukur"),60)

    def test_stops_when_the_disk_is_nearly_full(self):
        with mock.patch.object(rekam_latihan.shutil,"disk_usage",return_value=NS(free=10)):
            with TrainingRecorder(self.folder) as recorder:
                recorder.observe(self.image,1.,patterns(1.))
        self.assertIn("sisa disk",recorder.stopped)
        self.assertEqual(recorder.saved,0)

    def test_failed_write_does_not_break_the_analysis(self):
        with mock.patch.object(Path,"write_bytes",side_effect=OSError("penuh")):
            with TrainingRecorder(self.folder,free_mb=0) as recorder:
                recorder.observe(self.image,1.,patterns(1.))
        recorder.observe(self.image,2.,patterns(2.))
        self.assertIn("penuh",recorder.stopped)

    def test_slow_disk_drops_frames_instead_of_waiting(self):
        gate = threading.Event()
        real = Path.write_bytes
        with mock.patch.object(Path,"write_bytes",lambda path,data:(gate.wait(5),real(path,data))[1]):
            with TrainingRecorder(self.folder,free_mb=0) as recorder:
                for n in range(1,31):
                    recorder.observe(self.image,float(n),patterns(float(n)))
                self.assertGreater(recorder.dropped,0)
                gate.set()
        self.assertEqual(recorder.saved+recorder.dropped,30)


if __name__ == "__main__":
    unittest.main()
