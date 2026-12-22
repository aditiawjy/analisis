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

    def test_empty_history(self):
        self.board.show_report(deque(),15)
        self.assertEqual(self.board.stats.cget("text"),"")


if __name__ == "__main__":
    unittest.main()
