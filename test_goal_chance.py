import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import by_minute, by_stall, chance_report, stall_report
from goal_chance import another_goal, minute_of, prediction_text, stalled, stalled_text


class GoalChanceTests(unittest.TestCase):
    def test_less_time_is_less_chance(self):
        found = [another_goal(m) for m in (0,30,60,80,89)]
        self.assertEqual(found,sorted(found,reverse=True))
        self.assertEqual((another_goal(0),another_goal(60),another_goal(60,15)),(90,54,32))

    def test_nothing_without_a_minute_or_after_the_end(self):
        for clock in ("",None,"--:--","90:00","93:10"):
            self.assertEqual(prediction_text(clock),"")
        self.assertEqual(minute_of("~73:30"),73.5)
        self.assertIn("ada gol lagi 54%, tidak ada gol 46%",prediction_text("60:00"))
        self.assertIn("15 menit ke depan",prediction_text("60:00"))
        self.assertNotIn("ke depan",prediction_text("80:00"))

    def test_compared_with_what_happened(self):
        with tempfile.TemporaryDirectory() as folder:
            with (Path(folder)/"x_15s.csv").open("w",newline="",encoding="utf-8") as file:
                out = csv.writer(file)
                out.writerow(["laga","menit","skor","nama_1","nama_2"])
                for laga,clock,score in ((1,"44:00","0-0"),(1,"69:00","0-0"),(1,"75:00","1-0"),(1,"12:00","1-0"),(1,"89:00","1-0"),
                                         (2,"59:00","1-1"),(2,"~89:30","1-1"),(3,"50:00","0-0"),(3,"60:00","1-0")):
                    out.writerow([laga,clock,score,"A","B"])
            asked = by_minute(folder)
        self.assertEqual(asked,{45:[True],60:[True,False],70:[True,False],80:[False,False]})
        self.assertIn("50% (1 dari 2 laga)",chance_report(asked))


class StalledTests(unittest.TestCase):
    row = dict(laga="1",pola="X",keyakinan="SEDANG",bola_masuk_total_60s=0,tembakan_a_60s=0,tembakan_b_60s=0,indeks_tempo=60,tengah_pct=40)

    def test_only_without_any_threat(self):
        rows = lambda **new:[dict(self.row,**new) for _ in range(4)]
        self.assertEqual(stalled(rows()),"")
        self.assertEqual(stalled(rows(indeks_tempo=40)),"temponya lambat")
        self.assertEqual(stalled(rows(tengah_pct="70.0",indeks_tempo="")),"bola lama di tengah")
        self.assertIn("temponya lambat dan bola lama di tengah, 1 menit tanpa",stalled_text(rows(indeks_tempo=40,tengah_pct=70)))
        for threat in (dict(bola_masuk_total_60s=1),dict(tembakan_b_60s=1)):
            self.assertEqual(stalled(rows(indeks_tempo=40,**threat)),"")

    def test_silent_when_too_little_was_seen(self):
        slow = dict(self.row,indeks_tempo=40)
        self.assertIsNone(stalled([slow]*3))
        self.assertIsNone(stalled([slow]*3+[dict(slow,laga="2")]))
        self.assertIsNone(stalled([dict(slow,pola="JEDA")]*2+[slow]*2))
        self.assertIsNone(stalled([dict(slow,keyakinan="RENDAH")]*4))
        self.assertEqual(stalled_text([slow]*3),"")

    def test_compared_with_what_happened(self):
        with tempfile.TemporaryDirectory() as folder:
            for name,rows in (("x_15s.csv",[dict(self.row,indeks_tempo=40,waktu=f"10:0{n//4}:{n%4*15:02}") for n in range(12)]),
                              ("x_gol.csv",[dict(laga="1",waktu="10:01:50",detik_sebelum_papan=5)])):
                with (Path(folder)/name).open("w",newline="",encoding="utf-8") as file:
                    out = csv.DictWriter(file,rows[0])
                    out.writeheader()
                    out.writerows(rows)
            found = by_stall(folder)
        self.assertEqual([hit for _,hit in found],[True]*4+[False]*4)
        self.assertIn("50% (4 dari 8 laporan)",stall_report(found))


if __name__ == "__main__":
    unittest.main()
