import csv
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from rekam_pertandingan import WindowPicture, record, wait_for_window
from test_window_capture import AREA, FakeDesktop
from window_capture import VideoSource


class WindowPictureTests(unittest.TestCase):
    def setUp(self):
        self.desktop = FakeDesktop()
        self.screen = NS(grab=lambda r:self.desktop.picture(self.desktop.top)[
            r["top"]:r["top"]+r["height"],r["left"]:r["left"]+r["width"]])
        self.area = dict(AREA)
        self.source = VideoSource(self.screen,self.area,self.desktop)
        self.picture = WindowPicture(self.source)

    def found(self):
        self.source.lock(1,time.monotonic())
        self.source.settle_by = None
        self.assertTrue(self.picture.ready())
        return self.picture.start()

    def test_a_window_on_top_is_not_recorded(self):
        size = self.found()
        self.desktop.top = 2                                # grey, covers the match
        image = self.picture.grab()
        self.assertEqual(image.shape[:2],(size["height"],size["width"]))
        self.assertGreater(image[:,:,1].mean(),110)

    def test_the_last_picture_stays_while_the_window_cannot_be_read(self):
        self.found()
        last = self.picture.grab()
        self.desktop.small = self.desktop.stuck = True      # minimised
        self.assertIs(self.picture.grab(),last)
        self.desktop.small = False
        self.source.target = None                           # lost: the screen now shows something else
        self.desktop.top = 2
        self.assertIs(self.picture.grab(),last)

    def test_the_size_of_the_recording_never_changes(self):
        size = self.found()
        self.area.update(width=AREA["width"]-40,height=AREA["height"]-20)
        self.assertEqual(self.picture.grab().shape[:2],(size["height"],size["width"]))

    def test_nothing_before_the_window_is_found(self):
        self.assertFalse(self.picture.ready())
        waits = []
        self.picture.ready = lambda:len(waits)>=3
        wait_for_window(self.picture,pause=waits.append)
        self.assertEqual(len(waits),3)

    def test_the_file_plays_as_fast_as_the_match(self):
        """A computer that manages only a few pictures a second repeats them."""
        self.found()
        grab = self.picture.grab
        self.picture.grab = lambda:(time.sleep(.2),grab())[1]
        with tempfile.TemporaryDirectory() as folder:
            video,times,count = record(None,Path(folder),20,1.5,self.picture)
            film = cv2.VideoCapture(str(video))
            frames = 0
            while film.read()[0]:
                frames += 1
            film.release()
            with times.open(encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))),count)
        self.assertEqual(frames,count)
        self.assertGreaterEqual(count,24)


if __name__ == "__main__":
    unittest.main()
