import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import by_minute, by_opening, by_stall, opening_report, chance_report, stall_report
from goal_chance import another_goal, by_side, headline, sides_text, minute_of, prediction_text, stalled, stalled_text, fading, fading_text, goalless, goalless_text


class GoalChanceTests(unittest.TestCase):
    def test_less_time_is_less_chance(self):
        found = [another_goal(m) for m in (0,30,60,80,89)]
        self.assertEqual(found,sorted(found,reverse=True))
        self.assertEqual((another_goal(0),another_goal(60),another_goal(60,15)),(91,58,32))

    def test_nothing_without_a_minute_or_after_the_end(self):
        for clock in ("",None,"--:--","93:00","95:10"):
            self.assertEqual(prediction_text(clock),"")
        self.assertEqual(minute_of("~73:30"),73.5)
        self.assertIn("ada gol lagi 58%, tidak ada gol 42%",prediction_text("60:00"))
        self.assertIn("15 menit ke depan",prediction_text("60:00"))
        self.assertNotIn("ke depan",prediction_text("80:00"))

    def test_more_shots_take_more_of_the_chance(self):
        row = dict(menit="60:00",skor="1-0",nama_1="NED",nama_2="MAR",tim_a="NED",tembakan_a_laga=8,tembakan_b_laga=2)
        self.assertEqual(by_side(row),[46,22])
        self.assertEqual(headline(row),"PELUANG GOL LAGI 58%   ·   NED 46%   ·   MAR 22%")
        self.assertIn("NED cetak gol lagi 46%, MAR 22%  (dari tembakan terbaca 8-2)",sides_text(row))
        # Team a may be the second on the board.
        turned = dict(row,tim_a="MAR",tembakan_a_laga=2,tembakan_b_laga=8)
        self.assertEqual((by_side(turned),sides_text(turned)),(by_side(row),sides_text(row)))
        one,other = by_side(dict(row,tembakan_a_laga=0,tembakan_b_laga=0))
        self.assertEqual(one,other)

    def test_no_side_without_the_names_or_shots(self):
        row = dict(menit="60:00",skor="1-0",nama_1="NED",nama_2="MAR",tim_a="NED",tembakan_a_laga=8,tembakan_b_laga=2)
        for change in (dict(nama_1=""),dict(skor=""),dict(tim_a="Merah"),dict(tembakan_b_laga="")):
            self.assertIsNone(by_side({**row,**change}))
            self.assertEqual(sides_text({**row,**change}),"")
            self.assertEqual(headline({**row,**change}),"PELUANG GOL LAGI 58%")
        self.assertEqual((by_side(dict(row,menit="")),headline(dict(row,menit=""))),(None,""))

    def test_busy_openings_beside_quiet_ones(self):
        with tempfile.TemporaryDirectory() as folder:
            with (Path(folder)/"x_15s.csv").open("w",newline="",encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("laga","menit","skor","tembakan_a_laga","tembakan_b_laga"))
                for match,pace,start in ((1,.4,45),(2,0,46),(3,.4,52)):      # the third was seen too late
                    for m in range(start,91):
                        writer.writerow((match,f"{m}:00","1-0" if match==1 and m>=70 else "0-0",round(pace*(m-start)),0))
            found = by_opening(folder)
        self.assertEqual(found,{"awal babak 1":[],"awal babak 2":[(6,1,30),(0,0,30)]})
        text = opening_report(found)
        self.assertIn("ada gol di 1 dari 1 laga (1 gol dalam 30 menit)",text)
        self.assertIn("Belum bisa disimpulkan",text)

    def test_added_time_is_still_play(self):
        self.assertGreater(another_goal(90),another_goal(92))
        self.assertIn("sampai akhir laga:  ada gol lagi 8%",prediction_text("90:00"))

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


class FadingTests(unittest.TestCase):
    def rows(self,**new):
        """PSG - RSO: PSG in front, 16 match minutes apart, the newest first."""
        old = dict(laga="2",menit="41:24",skor="3-0",nama_1="PSG",nama_2="RSO",tim_a="PSG",
                   tembakan_a_laga="5",tembakan_b_laga="2",potong_operan_a_laga="3",potong_operan_b_laga="0")
        return [{**old,"menit":"~57:46","skor":"3-1","tembakan_b_laga":"4","potong_operan_b_laga":"3",**new},dict(old,menit=""),old]

    def test_the_side_in_front_stopped_shooting(self):
        self.assertEqual(fading(self.rows()),"PSG tidak menembak dalam 15 menit, RSO menembak 2x, operannya dipotong 3x")
        self.assertIn("KENDUR:  PSG",fading_text(dict(kendur=fading(self.rows()))))
        turned = [dict(r,nama_1="RSO",nama_2="PSG",skor="-".join(r["skor"].split("-")[::-1])) for r in self.rows()]
        self.assertTrue(fading(turned).startswith("PSG "))
        self.assertTrue(fading(self.rows(skor="0-1",tembakan_a_laga="6",tembakan_b_laga="2",potong_operan_b_laga="0")).startswith("RSO "))

    def test_not_while_it_attacks_or_nobody_leads(self):
        for new in (dict(tembakan_a_laga="6"),dict(skor="3-3"),dict(tembakan_b_laga="2",potong_operan_b_laga="1")):
            self.assertEqual(fading(self.rows(**new)),"")

    def test_silent_when_it_cannot_be_told(self):
        for new in (dict(tim_a="Gelap"),dict(menit=""),dict(skor=""),dict(tembakan_a_laga="0"),dict(laga="3"),dict(menit="50:00"),dict(menit="75:00")):
            self.assertIsNone(fading(self.rows(**new)),new)
        self.assertIsNone(fading([]))
        self.assertEqual((fading_text({}),fading_text(dict(kendur="TIDAK"))),("",""))


class GoallessTests(unittest.TestCase):
    def rows(self,**new):
        """POR - GHA 0-0: the newest report and one from 25 match minutes earlier."""
        now = dict(laga="1",menit="41:25",skor="0-0",nama_1="POR",nama_2="GHA",tim_a="POR",
                   tembakan_a_laga="3",tembakan_ditangkap_a_laga="0",tembakan_ditepis_a_laga="1",tembakan_melenceng_a_laga="2",
                   tembakan_b_laga="11",tembakan_ditangkap_b_laga="3",tembakan_ditepis_b_laga="5",tembakan_melenceng_b_laga="1")
        return [{**now,**new},dict(now,menit="16:00")]

    def few(self,shots,**new):
        return self.rows(tembakan_a_laga=shots,tembakan_ditepis_a_laga=0,tembakan_melenceng_a_laga=0,skor="0-1",**new)

    def test_keeper_or_aim(self):
        text = "POR 2 dari 3 tembakan melenceng, 1 ditahan kiper  |  GHA ditahan kiper POR, 8 dari 11 tembakan"
        self.assertEqual(goalless(self.rows()),text)
        self.assertEqual(goalless_text(dict(belum_gol=text)),"BELUM GOL:  "+text)
        # Team a on the right of the board: the names follow their own numbers.
        self.assertEqual(goalless(self.rows(nama_1="GHA",nama_2="POR")),"  |  ".join(text.split("  |  ")[::-1]))

    def test_a_side_that_scored_is_left_out(self):
        self.assertEqual(goalless(self.rows(skor="0-1")),"POR 2 dari 3 tembakan melenceng, 1 ditahan kiper")
        self.assertEqual(goalless(self.rows(skor="1-1")),"")

    def test_few_shots_count_after_twenty_minutes(self):
        self.assertEqual(goalless(self.few(0)),"POR belum ada tembakan terbaca")
        self.assertEqual(goalless(self.few(2)),"POR baru 2 tembakan terbaca")
        self.assertEqual(goalless(self.few(0,menit="30:00")),"")
        self.assertEqual(goalless(self.few(5)),"")              # most of them unclear: no reason is made up

    def test_silent_when_it_cannot_be_told(self):
        for new in (dict(skor=""),dict(tim_a="Merah"),dict(nama_2=""),dict(tembakan_ditepis_b_laga="")):
            self.assertIsNone(goalless(self.rows(**new)),new)
        self.assertIsNone(goalless([]))
        self.assertEqual((goalless_text({}),goalless_text(dict(belum_gol="TIDAK"))),("",""))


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
