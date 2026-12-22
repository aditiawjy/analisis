import unittest

import cv2
import numpy as np

from match_patterns import SceneFilter


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.gate = SceneFilter()
        self.now = 0.
        random = np.random.default_rng(1)
        rough = cv2.resize(random.integers(0,60,(40,300),np.uint8),(1800,360))
        self.pitch = np.dstack([rough//3,90+rough,rough//3])

    def play(self,seconds,board=True,cut=False):
        """Feed a panning pitch; return the reasons given."""
        reasons = []
        for i in range(round(seconds*6)):
            self.now += 1/6
            x = round(self.now*97)%1100
            frame = self.pitch[:,x:x+640].copy()
            if board:
                cv2.rectangle(frame,(30,14),(150,44),(250,250,250),-1)
                cv2.putText(frame,"GHA 1 ROU 2",(34,34),cv2.FONT_HERSHEY_SIMPLEX,.45,(10,10,10),1)
            first = cut and i==0
            reasons.append(self.gate.observe(frame,self.now,90 if first else 5,0. if first else .5))
        return reasons

    def test_view_without_the_board_after_a_cut_is_a_replay(self):
        self.assertEqual(set(self.play(10)),{""})
        self.play(.5,False,True)
        self.assertEqual(set(self.play(6,False)),{"Dugaan replay"})
        self.play(1,True,True)
        self.assertEqual(set(self.play(5)),{""})

    def test_cut_with_the_board_still_shown_is_live(self):
        self.play(10)
        self.play(1,True,True)
        self.assertEqual(set(self.play(5)),{""})

    def test_board_fading_without_a_cut_does_not_stop_counting(self):
        self.play(10)
        self.assertEqual(set(self.play(12,False)),{""})

    def test_video_without_a_board_is_never_held(self):
        self.assertEqual(set(self.play(12,False)),{""})
        self.play(1,False,True)
        self.assertEqual(set(self.play(6,False)),{""})

    def test_changed_layout_is_not_held_forever(self):
        self.play(10)
        self.play(1,False,True)
        self.assertEqual(self.play(42,False)[-1],"")

    def shifted(self,seconds,cut=False):
        """The same board, but 14 pixels further down the picture."""
        reasons = []
        for i in range(round(seconds*6)):
            self.now += 1/6
            x = round(self.now*97)%1100
            frame = self.pitch[:,x:x+640].copy()
            cv2.rectangle(frame,(44,28),(164,58),(250,250,250),-1)
            cv2.putText(frame,"GHA 1 ROU 2",(48,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(10,10,10),1)
            first = cut and i==0
            reasons.append(self.gate.observe(frame,self.now,90 if first else 5,0. if first else .5))
        return reasons

    def test_moved_picture_is_not_a_replay_once_reported(self):
        self.play(10)
        self.shifted(1,True)
        self.assertEqual(set(self.shifted(3)),{"Dugaan replay"})
        self.gate.moved()
        self.assertEqual(set(self.shifted(10)),{""})

    def test_running_clock_ends_a_false_replay(self):
        self.play(10)
        self.shifted(1,True)
        self.shifted(2)
        self.gate.clock_seen("32:12",self.now)
        self.assertTrue(self.gate.replay)
        self.shifted(2)
        self.gate.clock_seen("32:24",self.now)
        self.assertEqual(set(self.shifted(8)),{""})

    def test_stopped_or_wild_clock_keeps_the_replay(self):
        self.play(10)
        self.play(1,False,True)
        for clock in ("32:12","32:12",None,"32:12","88:40","12:01"):
            self.play(2,False)
            self.gate.clock_seen(clock,self.now)
            self.assertTrue(self.gate.replay)


if __name__ == "__main__":
    unittest.main()
