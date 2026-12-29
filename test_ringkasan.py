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

    def test_shots_on_target_saves_corners_and_players(self):
        """The counters start again once; the keeper of a team saves the shots of the other."""
        def shots(i,own,rival):
            columns = {f"tembakan_{kind}_{k}_laga":"0" for kind in ("tepat",*ringkasan.RESULTS) for k in "ab"}
            columns.update({f"tembakan_{near}{k}_laga":str(own) for near in ("","dekat_") for k in "ab"})
            columns.update(tembakan_tepat_a_laga=str(own),tembakan_ditangkap_b_laga=str(rival),tembakan_melenceng_a_laga="1",
                           pojok_a_laga=str(own),pojok_b_laga="0",potong_operan_a_laga="0",potong_operan_b_laga=str(own),pemain_bagus_a="SILVA 8,6 (2 gol)" if i else "",
                           pemain_kurang_a="",pemain_bagus_b="",pemain_kurang_b="")
            return row(i,**columns)
        rows = [shots(0,1,0),shots(1,3,2),shots(2,0,0),shots(3,1,1)]
        d = ringkasan.analyse(rows)
        self.assertEqual(d["aimed"][0],[4,1,3,0,4])
        self.assertEqual(d["form"][0],["SILVA 8,6 (2 gol)",""])
        page = ringkasan.section_html(d,1,False)
        for text in ("Tembakan tepat sasaran</th><td>4<","Kiper menangkap</th><td>3<","Sepak pojok</th><td>4<","Interception, operan lawan yang dipotong</th><td>0</td><td>4<",
                     "SILVA 8,6 (2 gol)","belum ada yang menonjol"):
            self.assertIn(text,page)
        self.assertNotIn("Interception",ringkasan.section_html(ringkasan.analyse([row(i) for i in range(4)]),1,False))
        self.assertNotIn("Sepak pojok",ringkasan.section_html(ringkasan.analyse([row(i) for i in range(4)]),1,False))

    def test_who_shot_and_whose_passes_were_cut_off(self):
        named = {f"pemain_{what}_{k}":"" for what,_ in ringkasan.DID for k in "ab"}
        rows = [row(i,**{**named,"pemain_tembakan_a":f"KANE {i}" if i else "","pemain_dipotong_b":"SILVA 2"}) for i in range(4)]
        page = ringkasan.section_html(ringkasan.analyse(rows),1,False)
        self.assertIn("Tembakan per pemain</th><td>KANE 3</td><td>belum terlihat<",page)
        self.assertIn("Operannya dipotong lawan</th><td>belum terlihat</td><td>SILVA 2<",page)
        self.assertNotIn("per pemain",ringkasan.section_html(ringkasan.analyse([row(i) for i in range(4)]),1,False))

    def test_numbers_the_game_showed_stand_first(self):
        said = {f"resmi_{name}_{part}":"" for name in ringkasan.SHOWN for part in (1,2,"menit")}
        rows = [row(i,nama_1="NED",nama_2="POL",tim_a="POL",tim_b="NED",**said) for i in range(4)]
        self.assertEqual(ringkasan.said_by_game(rows),[])
        rows[-1].update(resmi_penguasaan_1="54",resmi_penguasaan_2="46",resmi_penguasaan_menit="82",resmi_pojok_1="0",resmi_pojok_2="3")
        self.assertEqual(ringkasan.said_by_game(rows),[("Penguasaan bola, angka resmi gim di menit 82","46%","54%"),
                                                       ("Sepak pojok, angka resmi gim","3","0")])
        self.assertIn("angka resmi gim di menit 82</th><td>46%</td><td>54%<",ringkasan.page(rows))
        rows[-1].update(tim_a="Biru",tim_b="Putih")         # nobody knows which team is which
        self.assertEqual(ringkasan.said_by_game(rows[-1:]),[])
        self.assertEqual(ringkasan.said_by_game([row(0)]),[])

    def test_players_are_kept_when_the_counters_start_again_at_the_end(self):
        def end(*parts):
            rows = [row(i,tembakan_a_laga=str(n),tembakan_b_laga="0",tembakan_dekat_a_laga="0",tembakan_dekat_b_laga="0",
                        pemain_bagus_a=good,pemain_kurang_a="",pemain_bagus_b="",pemain_kurang_b="") for i,(n,good) in enumerate(parts)]
            return ringkasan.players_seen(rows,"a")
        self.assertEqual(end((4,""),(5,"SILVA 8,6"),(0,""),(1,"")),["SILVA 8,6",""])
        self.assertEqual(end((4,"SILVA 7,1"),(5,"SILVA 7,1"),(5,""),(6,"")),["",""])       # he simply fell back
        self.assertEqual(end((5,"SILVA 7,1"),(0,""),(2,"KANE 7,4")),["KANE 7,4",""])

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