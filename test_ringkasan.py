import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import ringkasan
from match_patterns import MatchPatterns
from monitor_video import AnalysisLogger, ReportClock, TempoTracker


def row(i,**changes):
    data = dict(waktu=f"10:{i//4:02d}:{i%4*15:02d}",detik=str(15*(i+1)),laga="1",warna_a="Biru",warna_b="Putih",
                tim_a="Biru",tim_b="Putih",pola="GERAK MAJU",gelombang_a="2",gelombang_b="0",gerak_pct="80",
                kontrol_pct="60",alasan_jeda="",menit="",skor="",nama_1="",nama_2="",keterbukaan_60s="Sedang",
                skor_keterbukaan_60s="50",bola_masuk_total_laga="0")
    for k in "ab":
        data.update({f"bola_masuk_{kind}_{k}_laga":"0" for kind in ringkasan.KINDS})
        data.update({f"pemain_masuk_{k}_30s":"1",f"masuk_tanpa_bola_{k}_30s":"0"})
    data.update(changes)
    return data


class SummaryTests(unittest.TestCase):
    def test_leading_team_and_overlapping_windows(self):
        d = ringkasan.analyse([row(i) for i in range(8)])
        self.assertEqual(ringkasan.attack_verdict(d),"Biru lebih banyak menyerang.")
        self.assertEqual(d["players"]["pemain_masuk_a"],4)
        self.assertEqual(len(d["minutes"]),2)
        self.assertEqual(d["trust"],"BAIK")

    def test_restarted_counter_keeps_earlier_entries(self):
        counts = [0,2,3,0,1]
        d = ringkasan.analyse([row(i,bola_masuk_serangan_b_laga=str(c),bola_masuk_total_laga=str(c))
                               for i,c in enumerate(counts)])
        self.assertEqual(d["entries"]["serangan_b"],4)
        self.assertEqual(len(d["moments"]),4)

    def test_unread_values_are_not_reported_as_zero_or_a_winner(self):
        rows = [row(i,gelombang_a="",gelombang_b="",gerak_pct="5",skor_keterbukaan_60s="",
                    pemain_masuk_a_30s="") for i in range(8)]
        d = ringkasan.analyse(rows)
        self.assertIn("Belum cukup data",ringkasan.attack_verdict(d))
        self.assertIn("Belum cukup data",ringkasan.openness_verdict(d))
        self.assertIsNone(d["players"]["pemain_masuk_a"])
        self.assertEqual(d["trust"],"RENDAH")
        self.assertIn("tidak terbaca",ringkasan.page(rows))

    def test_changed_colours_are_separate_and_text_is_escaped(self):
        rows = [row(i) for i in range(4)]+[row(i,warna_a="Merah",tim_a="<b>",skor="1-0") for i in range(4,8)]
        html = ringkasan.page(rows)
        self.assertIn("Bagian 2",html)
        self.assertNotIn("(<b>)",html)
        self.assertIn("Belum ada pertandingan",ringkasan.page([row(0,pola="JEDA")]))

    def test_old_log_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/"analisis_20261222_100000_15s.csv"
            log.write_text("waktu,pola\n10:00,JEDA\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                ringkasan.write(log)

    def test_closing_the_app_leaves_a_page_and_plain_terminal_text(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(out):
            with AnalysisLogger(Path(d)/"game.csv") as logger:
                ReportClock(MatchPatterns(),TempoTracker(),logger,0).tick(60)
                self.assertTrue((Path(d)/"game_ringkasan.html").exists())
                (Path(d)/"game_ringkasan.html").unlink()
            self.assertTrue((Path(d)/"game_ringkasan.html").exists())
            with (Path(d)/"game_15s.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))),4)
        text = out.getvalue()
        self.assertIn("Ringkasan pertandingan:",text)
        for old in ("LAPORAN 15 DETIK","RANGKUMAN","Gelombang","Keyakinan"):
            self.assertNotIn(old,text)


if __name__ == "__main__":
    unittest.main()