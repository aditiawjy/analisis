import tkinter as tk
import unittest
from collections import deque

from dashboard import Dashboard


class ReportTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        details = tk.Toplevel(self.root)
        details.withdraw()
        self.board = Dashboard(self.root,dict(left=0,top=0,width=802,height=454),details)
        self.root.withdraw()

    def test_reports_from_the_clock_are_shown(self):
        # ReportClock keeps its reports in a deque, newest first.
        history = deque(maxlen=4)
        for i in range(6):
            history.appendleft(dict(waktu=f"10:00:{i:02d}",kesimpulan=f"Laporan ke-{i}.",keyakinan="SEDANG"))
            self.board.show_report(history,9,"60 d | x\nKesimpulan menit | Jeda 0/4" if i>=3 else "")
        self.assertIn("Laporan ke-5.",self.board.hint.cget("text"))
        older = self.board.stats.cget("text")
        self.assertIn("Kesimpulan menit",older)
        if not self.board.compact:
            self.assertIn("Laporan ke-4.",older)
        self.assertNotIn("Laporan ke-5.",older)

    def test_compact_monitor(self):
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        self.board.patterns = MatchPatterns()
        self.board.blocked = True
        with patch.object(self.root,"winfo_height",return_value=826):
            self.board.refresh(None,5)
        self.assertTrue(self.board.compact)
        self.assertEqual(int(self.board.stats.cget("height")),1)
        self.board.tempo.config(text="Laporan baru 14 detik lagi")
        self.board.engine.config(text="Kamera 15/20 · Bola tidak terlihat")
        self.root.update_idletasks()
        self.assertLess(self.board.engine.master.winfo_reqwidth(),736)

    def lines(self,height,details=False):
        """Text of the count labels in a window of this height."""
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        self.board.patterns = MatchPatterns()
        self.board.blocked = True
        with patch.object(self.root,"winfo_height",return_value=height), \
                patch.object(self.board.details,"winfo_viewable",return_value=details):
            self.board.refresh(None,5)
            self.board.update_penalty(5)
        return [w.cget("text").split("\n") for w in (self.board.defense,self.board.penalty,self.board.ball_entries)]

    def test_every_line_fits_its_label(self):
        for height,expected in ((980,(6,3,4)),(780,(3,3,4)),(640,(3,3,3)),(780,(3,3,4)),(980,(6,3,4))):
            found = self.lines(height)
            self.assertEqual(tuple(map(len,found)),expected)
            for rows,widget in zip(found,(self.board.defense,self.board.penalty,self.board.ball_entries)):
                self.assertEqual(int(widget.cget("height")),len(rows))
            shown = height>=740
            self.assertEqual((bool(self.board.stats.winfo_manager()),bool(self.board.note.winfo_manager())),(shown,shown))

    def test_lines_left_out_are_in_the_detail_window(self):
        self.lines(640)
        self.assertEqual(self.board.full.cget("text"),"")
        self.lines(640,True)
        full = self.board.full.cget("text")
        for text in ("Bola melewati garis bek","Bek dilewati (giring)","Garis ditembus umpan",
                     "Tembakan tembus pertahanan","Kotak sendiri","Masuk tanpa bola","Tembus ke kotak lawan"):
            self.assertIn(text,full)

    def test_short_line_shows_both_teams_in_the_narrowest_window(self):
        from tkinter import font
        from types import SimpleNamespace as NS
        from dashboard import defense_text
        counts = NS(counts=lambda *a:(12,24),indications=lambda *a:(3,14))
        text = defense_text(counts,["Kuning","Oranye"],0,True)
        self.assertEqual(text.count("12 (+3?) / 24 (+14?)"),2)
        self.assertLess(font.Font(self.root,self.board.defense.cget("font")).measure(text),528)

    def test_order_is_restored_after_growing(self):
        order = [str(w) for w in self.root.pack_slaves()]
        self.lines(640)
        self.lines(980)
        self.assertEqual([str(w) for w in self.root.pack_slaves()],order)

    def test_yolo_recovery_warning(self):
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        p = self.board.patterns = MatchPatterns()
        p.tracker.recovery.enabled = True
        p.tracker.recovery.retry_at = 14
        self.board.blocked = True
        self.board.refresh(None,10)
        self.assertEqual(self.board.warning.cget("fg"),"#ff7777")
        self.assertIn("4 detik",self.board.warning.cget("text"))
        self.assertIn("dijeda",self.board.chance.cget("text"))
        p.tracker.recovery.enabled = False
        with patch.object(self.board.advice,"update",return_value=""):
            self.board.warn(15)
        self.assertFalse(self.board.warning.winfo_manager())

    def test_empty_history(self):
        self.board.show_report(deque(),15)
        self.assertEqual(self.board.stats.cget("text"),"")


if __name__ == "__main__":
    unittest.main()
