import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import rekap
from monitor_video import AnalysisLogger

COUNTED = [f"{name}_{k}_laga" for name in ("tembakan","tembakan_tepat","tembakan_dekat","tembakan_melenceng",
                                           "tembakan_ditangkap","tembakan_ditepis","pojok","bola_masuk_serangan") for k in "ab"]


def row(time,clock,score="0-0",names=("WAL","BEL"),laga=1,teams=None,**more):
    teams = names if teams is None else teams
    return {**dict(waktu=time,laga=str(laga),skor=score,nama_1=names[0],nama_2=names[1],menit=clock,warna_a="Merah",warna_b="Putih",
                   tim_a=teams[0],tim_b=teams[1],pola="GERAK MAJU",skor_keterbukaan_60s="60",indeks_tempo="50",gerak_pct="70",
                   angka_tempo_laga="55",dilanjutkan_sejak=""),**dict.fromkeys(COUNTED,"0"),**{k:str(v) for k,v in more.items()}}


class RecapTests(unittest.TestCase):
    def setUp(self):
        self.place = tempfile.TemporaryDirectory()
        self.addCleanup(self.place.cleanup)
        self.folder = Path(self.place.name)

    def log(self,stamp,*rows):
        path = self.folder/f"analisis_{stamp}_15s.csv"
        with path.open("w",newline="",encoding="utf-8") as file:
            table = csv.DictWriter(file,fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
        return path

    def test_a_match_split_by_a_restart_is_one_line(self):
        self.log("20261227_110000",row("11:00:15","44:00",tembakan_a_laga=1),
                 row("11:02:00","55:00",tembakan_a_laga=2,tembakan_b_laga=1,tembakan_ditepis_b_laga=1))
        self.log("20261227_110500",row("11:05:15","",names=("",""),score="",warna_a="Tim A"),
                 row("11:05:30","70:00",tembakan_a_laga=2,tembakan_b_laga=1,tembakan_ditepis_b_laga=1,dilanjutkan_sejak="11:00"),
                 row("11:10:00","93:00","0-1",tembakan_a_laga=2,tembakan_b_laga=4,tembakan_ditepis_b_laga=2,dilanjutkan_sejak="11:00"))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["tim_1"],q["skor_akhir"],q["tim_2"],q["total_gol"]),("WAL","0-1","BEL",1))
        self.assertEqual((q["tembakan_1"],q["tembakan_2"],q["kiper_tepis_1"],q["kiper_tepis_2"]),(2,4,2,0))
        self.assertEqual((q["mulai"],q["selesai"],q["tanggal"]),("11:00:15","11:10:00","27/12/2026"))

    def test_a_name_that_lost_its_thin_letter_is_filled_in(self):
        self.log("20261227_195453",row("19:55:53","44:24",names=("TA","UKR")),row("20:10:53","94:32","0-2",names=("TA","UKR")))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["tim_1"],q["skor_akhir"],q["tim_2"]),("ITA","0-2","UKR"))

    def test_counters_that_started_again_are_added_once(self):
        self.log("20261227_110000",row("11:00:15","50:00",tembakan_a_laga=3),
                 row("11:01:00","55:00",tembakan_a_laga=4,angka_tempo_laga=""),         # the tempo falls away in a pause
                 row("11:01:15","56:00",tembakan_a_laga=4),
                 row("11:02:00","",names=("",""),score="",warna_a="Tim A"),
                 row("11:03:00","62:00",tembakan_a_laga=1))
        self.assertEqual(rekap.update(self.folder)[0]["tembakan_1"],5)

    def test_players_are_added_over_all_matches(self):
        empty = {f"pemain_{what}_{k}":"" for what in rekap.DEEDS for k in "ab"}
        self.log("20261227_110000",row("11:00:15","0:00",**{**empty,"pemain_tembakan_b":"LUKAKU (9) 1"}),
                 row("11:08:00","90:00",**{**empty,"pemain_tembakan_b":"LUKAKU (9) 3; DOKU (11) 1","pemain_dipotong_a":"JAMES (20) 2"}))
        self.log("20261227_130000",row("13:00:15","0:00",names=("BEL","FRA"),**{**empty,"pemain_tembakan_a":"LUKAKO (9) 1"}),
                 row("13:01:00","20:00",names=("BEL","FRA"),**{**empty,"pemain_tembakan_a":"LUKAKO (9) 2"}),
                 row("13:01:15","",names=("",""),score="",warna_a="Tim A",**empty),          # the counters start again
                 row("13:08:00","90:00",names=("BEL","FRA"),**{**empty,"pemain_tembakan_a":"LUKAKO (9) 1"}))
        lines = rekap.update(self.folder)
        self.assertEqual((lines[0]["pemain_tembakan_1"],lines[0]["pemain_tembakan_2"],lines[1]["pemain_tembakan_1"]),
                         ("-","LUKAKU (9) 3; DOKU (11) 1","LUKAKO (9) 3"))
        self.assertEqual([(p["tim"],p["nama"],p["tembakan"],p["laga"],p["tembakan_per_90"]) for p in rekap.players(lines)],
                         [("BEL","LUKAKU",6,2,3.0),("BEL","DOKU",1,2,.5),("WAL","JAMES",0,1,0.0)])
        with (self.folder/rekap.PLAYERS).open(newline="",encoding="utf-8-sig") as file:
            self.assertEqual(sum(int(r["dipotong"]) for r in csv.DictReader(file)),2)
        self.assertIn("Paling sering menembak",(self.folder/rekap.PAGE).read_text(encoding="utf-8"))

    def test_a_name_read_wrong_is_still_the_same_player(self):
        self.assertTrue(rekap.one_player(("ROSENTOFINMINO",9),("ROBERTO FIRMINO",9)))
        self.assertTrue(rekap.one_player(("A. MARTIAL",None),("A.MARTIAL",9)))
        self.assertFalse(rekap.one_player(("S. MANE",10),("H. KANE",9)))
        self.assertEqual(rekap.people("O'NEIL (7) 2; SILVA 1; "),[("O'NEIL",7,2),("SILVA",None,1)])

    def test_the_first_name_on_the_board_may_be_team_b(self):
        self.log("20261227_110000",row("11:00:15","50:00",teams=("",""),tembakan_a_laga=1,pojok_b_laga=2),
                 row("11:01:00","55:00",teams=("BEL","WAL"),tembakan_a_laga=3,pojok_b_laga=2))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["tembakan_1"],q["tembakan_2"],q["pojok_1"],q["pojok_2"]),(0,3,2,0))

    def test_numbers_the_game_showed_are_kept_with_their_minute(self):
        said = {f"resmi_{name}_{part}":"" for name in rekap.SHOWN for part in (1,2,"menit")}
        self.log("20261227_110000",row("11:00:15","50:00",**said),
                 row("11:01:00","55:00",**{**said,"resmi_pojok_1":0,"resmi_pojok_2":4,"resmi_pojok_menit":54}),
                 row("11:02:00","60:00",**said))                # the program was started again
        (q,) = rekap.update(self.folder)
        self.assertEqual([q[f"resmi_pojok_{part}"] for part in (1,2,"menit")],["0","4","54"])
        self.assertEqual(q["resmi_tembakan_1"],"")
        self.assertIn("sepak pojok 0 - 4 (menit 54)",(self.folder/rekap.PAGE).read_text(encoding="utf-8"))
        # An older log knows nothing of them.
        self.log("20261227_150000",row("15:00:15","50:00",names=("MEX","SCO")),row("15:01:00","55:00",names=("MEX","SCO")))
        self.assertEqual(rekap.update(self.folder,True)[-1]["resmi_pojok_1"],"")

    def test_two_matches_watched_by_turns(self):
        self.log("20261227_110000",row("11:00:15","50:00",tembakan_a_laga=1),
                 row("11:01:00","20:00","1-0",("POR","GHA"),2,tembakan_a_laga=2),
                 row("11:02:00","59:00",laga=3,tembakan_a_laga=2),
                 row("11:03:00","28:00","1-1",("POR","GHA"),4),
                 row("11:20:00","05:00",laga=5))                # the same teams play again
        found = rekap.update(self.folder)
        self.assertEqual([(q["tim_1"],q["menit_awal"],q["menit_akhir"],q["tembakan_1"]) for q in found],
                         [("WAL",50,59,3),("POR",20,28,2),("WAL",5,5,0)])

    def test_passes_cut_off_are_a_sign_only_when_always_counted(self):
        def watched(first,last,counted=True):
            rows = [row(f"11:{i:02}:00",f"{40+i*5}:00") for i in range(first,last)]
            for i,r in zip(range(first,last),rows):
                if counted:
                    r.update(potong_operan_a_laga=min(i,3),potong_operan_b_laga=1)
            return rows
        self.log("20261227_110000",*watched(0,12))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["potong_operan_1"],q["potong_operan_2"],q["potong_operan_paruh_awal"]),(3,1,4))
        self.assertIn("<td>3 - 1</td>",rekap.page([q]))
        self.log("20261227_110000",*watched(0,3,False))         # the program was updated during the match
        self.log("20261227_110300",*watched(3,12))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["potong_operan_1"],q["potong_operan_paruh_awal"],q["pojok_paruh_awal"]),(3,"",0))

    def test_what_was_not_measured_stays_empty(self):
        old = row("11:00:15","50:00")
        for name in list(old):
            if name.startswith(("pojok","tembakan_tepat")):
                del old[name]
        self.log("20261227_110000",old)
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["pojok_1"],q["tepat_2"],q["tembakan_1"],q["gol_sesudahnya"]),("","",0,""))
        self.assertEqual((q["kiper_tepis_1"],q["melenceng_1"]),("",""))
        self.log("20261228_110000",row("11:00:15","50:00",names=("",""),score=""))
        self.assertEqual(len(rekap.update(self.folder)),1)

    def test_goals_after_the_first_part(self):
        self.log("20261227_110000",row("11:00:15","02:00"),row("11:00:30","03:00"),row("11:00:45","~04:10"),
                 row("11:04:00","30:00","1-0",tembakan_tepat_a_laga=2),row("11:08:00","60:00","1-0",tembakan_tepat_a_laga=5),
                 row("11:11:30","90:00","2-1",tembakan_tepat_a_laga=6),row("11:11:45","91:00","2-1",tembakan_tepat_a_laga=6),
                 row("11:12:00","92:00","2-1",tembakan_tepat_a_laga=6))
        (q,) = rekap.update(self.folder)
        self.assertEqual((q["pantauan"],q["tepat_paruh_awal"],q["gol_sesudahnya"],q["tepat_1"]),("penuh",2,2,6))

    def test_updating_again_changes_nothing_and_lost_logs_are_kept(self):
        first = self.log("20261227_110000",row("11:00:15","50:00","1-0"),row("11:05:00","92:00","2-0"))
        lines = rekap.update(self.folder)
        self.log("20261227_120000",row("12:00:15","50:00","0-0",("ARS","RMA")))
        first.unlink()
        text = lambda rows:[{k:str(v) for k,v in q.items()} for q in rows]
        both = rekap.update(self.folder)
        self.assertEqual(text(both)[:1],text(lines))
        self.assertEqual(len(both),2)
        self.assertEqual(text(rekap.update(self.folder)),text(both))
        with (self.folder/rekap.TABLE).open(newline="",encoding="utf-8-sig") as file:
            self.assertEqual([q["tim_1"] for q in csv.DictReader(file)],["WAL","ARS"])
        self.assertIn("ARS - RMA",(self.folder/rekap.PAGE).read_text(encoding="utf-8"))

    def test_signs_are_only_named_when_they_are_clear(self):
        def lines(n,after):
            empty = dict.fromkeys(rekap.FIELDS,"")
            return [dict(empty,tanggal="27/12/2026",mulai="11:00:00",tim_1="A",tim_2="B",skor_akhir="1-0",total_gol=1,pantauan="penuh",
                         tepat_paruh_awal=k%8,gol_sesudahnya=after(k)) for k in range(n)]
        self.assertIn("baru 12 dari 20 laga",rekap.page(lines(12,lambda k:k%8)))
        self.assertIn("Yang diikuti lebih banyak gol: tembakan tepat.",rekap.page(lines(32,lambda k:k%8//2)))
        self.assertIn("Belum ada tanda",rekap.page(lines(32,lambda k:k//8%2)))

    def test_the_program_adds_a_line_when_the_match_is_over(self):
        out = io.StringIO()
        with redirect_stdout(out),AnalysisLogger(self.folder/"analisis_20261227_110000.csv") as logger:
            logger.write_15(row("11:00:15","50:00","1-0"))
            logger.next_match(0)
            logger._recap.join(10)
            self.assertIn("WAL,BEL,1-0",(self.folder/rekap.TABLE).read_text(encoding="utf-8-sig"))
            logger.write_15(row("11:20:15","10:00","0-0",("ARS","RMA"),2))
        self.assertEqual(len((self.folder/rekap.TABLE).read_text(encoding="utf-8-sig").splitlines()),3)
        self.assertIn("Rekap laga: ARS 0-0 RMA tercatat, 2 laga",out.getvalue())


if __name__ == "__main__":
    unittest.main()
