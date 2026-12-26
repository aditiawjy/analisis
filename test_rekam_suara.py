import csv
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from rekam_suara import LONGEST, RATE, SoundRecorder, Track


def samples(path):
    with wave.open(str(path)) as file:
        return file.readframes(file.getnframes())


class TrackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_gaps_become_silence_so_the_clock_stays_right(self):
        track = Track(self.folder,100.)
        half = b"\1\0"*(RATE//2)
        self.assertTrue(track.add(100.,half))
        self.assertTrue(track.add(100.502,half))        # ordinary jitter
        self.assertTrue(track.add(103.,half))
        sound = samples(track.path)                     # readable while recording
        track.close()
        self.assertEqual(len(sound),2*round(3.5*RATE))
        self.assertEqual(sound[2*3*RATE:],half)
        self.assertFalse(any(sound[2*RATE:2*3*RATE]))

    def test_a_long_absence_needs_a_new_file(self):
        track = Track(self.folder,100.)
        self.addCleanup(track.close)
        self.assertFalse(track.add(101+LONGEST,b"\1\0"))
        other = Track(self.folder,140.)
        other.close()
        self.assertEqual(other.path.name,"suara_2.wav")
        with (self.folder/"suara.csv").open(encoding="utf-8") as file:
            table = list(csv.DictReader(file))
        self.assertEqual([(r["berkas"],float(r["detik_mulai"])) for r in table],
                         [("suara_1.wav",100.),("suara_2.wav",140.)])


class FakeSound:
    """A tenth of a second of sound for every read."""
    opened = []

    def __init__(self,pid):
        self.opened.append(pid)
        self.at = time.perf_counter()
        self.closed = False

    def read(self):
        time.sleep(.002)
        self.at += .1
        return [(self.at-.1,b"\5\0"*(RATE//10))]

    def close(self):
        self.closed = True


class RecorderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        FakeSound.opened = []
        silent = mock.patch("builtins.print")
        self.print = silent.start()
        self.addCleanup(silent.stop)

    def until(self,condition):
        end = time.monotonic()+5
        while not condition():
            self.assertLess(time.monotonic(),end)
            time.sleep(.005)

    def said(self,text):
        return any(text in str(c.args) for c in self.print.call_args_list)

    def test_sound_goes_to_the_folder_of_the_match(self):
        first,second = self.folder/"a",self.folder/"b"
        first.mkdir()
        second.mkdir()
        where = [None]
        with SoundRecorder(lambda:7,lambda:where[0],FakeSound) as recorder:
            time.sleep(.05)
            self.assertEqual(recorder.saved,0)          # no match, nothing kept
            where[0] = first
            self.until(lambda:recorder.saved>2)
            where[0] = second
            self.until(lambda:(second/"suara_1.wav").exists())
        self.assertGreaterEqual(len(samples(first/"suara_1.wav")),2*2*RATE)
        self.assertTrue(self.said("ikut direkam"))

    def test_follows_another_window(self):
        pid = [None]
        with SoundRecorder(lambda:pid[0],lambda:self.folder,FakeSound) as recorder:
            with mock.patch.object(recorder.stopping,"wait",lambda s:time.sleep(.001)):
                pid[0] = 7
                self.until(lambda:recorder.saved>1)
                pid[0] = 8
                self.until(lambda:FakeSound.opened==[7,8])

    def test_failure_leaves_the_pictures_alone(self):
        def broken(pid):
            raise OSError("tidak didukung")
        recorder = SoundRecorder(lambda:7,lambda:self.folder,broken)
        with mock.patch.object(recorder.stopping,"wait",lambda s:None):
            recorder.thread.join(8)
        self.assertFalse(recorder.thread.is_alive())
        self.assertTrue(self.said("tetap jalan"))
        recorder.close()

    def test_silence_is_reported_once(self):
        class Mute(FakeSound):
            def read(self):
                return [(at,bytes(len(data))) for at,data in super().read()]
        with mock.patch("rekam_suara.QUIET",.02):
            with SoundRecorder(lambda:7,lambda:self.folder,Mute) as recorder:
                self.until(lambda:recorder.saved>3)
        found = [c for c in self.print.call_args_list if "tidak terdengar" in str(c.args)]
        self.assertEqual(len(found),1)


if __name__ == "__main__":
    unittest.main()
