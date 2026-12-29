import unittest
from collections import deque
from types import SimpleNamespace as NS

from peringatan import Warning, diagnose


class WarningTests(unittest.TestCase):
    def setUp(self):
        self.p = NS(quality=deque(),tracker=NS(teams=("Merah","Biru"),
                    orientation=NS(manual=False,conflict=False)))

    def fill(self,seconds,seen=True,both=True,reason="",start=0):
        self.p.quality.extend((start+i*.2,seen,both,False,reason) for i in range(int(seconds*5)+1))

    def test_good_reading_has_no_warning(self):
        self.fill(30)
        self.assertEqual(diagnose(self.p,30),"")

    def test_slow_reading(self):
        self.p.quality.extend((i*.24,True,True,False,"") for i in range(126))
        self.assertIn("Pembacaan lambat",diagnose(self.p,30))
        self.p.tracker.orientation.conflict = True      # what the user can settle at once comes first
        self.assertIn("sisi gawang",diagnose(self.p,30))

    def test_frozen_video(self):
        self.fill(20)
        self.fill(10,False,False,"Gambar diam",20)
        self.assertIn("Putar lagi",diagnose(self.p,30))
        self.assertIn("buka_saba.py",diagnose(self.p,30,covered=True))

    def test_short_replay_is_normal(self):
        self.fill(20)
        self.fill(6,False,False,"Di luar lapangan",20)
        self.assertEqual(diagnose(self.p,26),"")

    def test_celebration_is_normal(self):
        self.fill(26,False,False)
        self.fill(4,False,False,"Dugaan replay",26)
        self.assertEqual(diagnose(self.p,30),"")

    def test_unseen_players_and_team(self):
        self.fill(30,False,False)
        self.assertIn("Perbesar",diagnose(self.p,30,width=802))
        self.assertNotIn("Perbesar",diagnose(self.p,30,width=1600))
        self.p.quality.clear()
        self.fill(30,True,False)
        self.assertIn("Merah dan Biru",diagnose(self.p,30))

    def test_doubtful_direction(self):
        self.fill(30)
        self.p.tracker.orientation.conflict = True
        self.assertIn("sisi gawang",diagnose(self.p,30))

    def test_warning_is_steady(self):
        from unittest.mock import patch
        w = Warning()
        with patch("builtins.print"):
            self.assertEqual(w.update("A",0),"")
            self.assertEqual(w.update("A",2),"A")
            self.assertEqual(w.update("",4),"A")
            self.assertEqual(w.update("",7.5),"")

    def test_the_terminal_is_not_filled_with_the_same_advice(self):
        """Seen live: the stream froze and vanished in turn, and the same two lines came every half minute."""
        from unittest.mock import patch
        w = Warning()
        with patch("builtins.print") as told:
            for now in range(0,300,5):
                text = "AB"[now//30%2]
                w.update(text,now)
                w.update(text,now+2)
                self.assertEqual(w.text,text)       # the window always shows it
        lines = [c.args[0] for c in told.call_args_list]
        self.assertEqual((lines.count("Peringatan: A"),lines.count("Peringatan: B")),(3,3))


if __name__ == "__main__":
    unittest.main()
