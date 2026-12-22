import unittest

from defense_tracker import Attack
from match_patterns import MatchPatterns, minute_summary
from possession_tracker import Sample


class AttackReportTests(unittest.TestCase):
    def setUp(self):
        self.p = MatchPatterns()
        self.p.tracker.teams = ("Merah","Putih")
        self.p.tracker.direction = 1
        self.p.tracker.orientation.manual = True
        self.report = dict(tim_a="Merah",tim_b="Putih",pola="GERAK BERGANTIAN",menyerang="",bertahan="",
                           keyakinan="RENDAH",wilayah_pct=0,dasar="",kesimpulan="Kedua tim maju bergantian.")
        self.p.movement_report = lambda end:dict(self.report)

    def attack(self,side,touches,began=5.,ended=9.,entered=None):
        a = Attack(side,began,began-3,[(began,t) for t in touches])
        a.ended,a.entered,a.result = ended,entered,"masuk" if entered else "gagal"
        self.p.attacks.waiting.append(a)

    def entry(self,t,key,team):
        self.p.entries.events.append((t,key))
        self.p.entries.origins[t] = [((t-1,team),(t-.5,team)),team]

    def test_entry_names_the_attacker(self):
        self.entry(6.,"b",1)
        self.entry(9.,"b",1)
        r = self.p.report_15(15.)
        self.assertEqual((r["menyerang"],r["bertahan"],r["keyakinan"]),("Putih","Merah","SEDANG"))
        self.assertEqual(r["kesimpulan"],"Putih menyerang, bola masuk kotak 2 kali.")
        self.entry(14.,"a",0)
        self.assertEqual(self.p.report_15(15.)["menyerang"],"Keduanya")

    def test_attack_without_entry_and_entry_only_seen_by_the_attack(self):
        self.attack(1,[0,0,0])
        self.assertIn("Merah menyerang, belum masuk kotak",self.p.report_15(15.)["kesimpulan"])
        self.p.attacks.waiting.clear()
        self.attack(1,[0,0,0],entered=9.)
        self.assertIn("Merah menyerang, bola masuk kotak",self.p.report_15(15.)["kesimpulan"])

    def test_single_touch_stays_unsure(self):
        self.attack(1,[0])
        self.assertEqual(self.p.report_15(15.)["keyakinan"],"RENDAH")

    def test_own_possession_is_not_an_attack(self):
        self.attack(1,[1,1,1])
        self.p.entries.events.append((6.,"a"))
        self.p.entries.origins[6.] = [((4.,1),(5.,1),(5.5,1)),1]
        self.assertEqual(self.p.report_15(15.)["menyerang"],"")

    def test_unknown_direction_and_break_name_nobody(self):
        self.entry(6.,"b",1)
        self.p.tracker.orientation.manual = False
        self.assertEqual(self.p.report_15(15.)["menyerang"],"")
        self.p.tracker.orientation.manual = True
        self.report["pola"] = "JEDA"
        self.assertEqual(self.p.report_15(15.)["menyerang"],"")

    def test_old_attack_is_not_repeated(self):
        self.entry(6.,"b",1)
        self.attack(-1,[1,1])
        self.assertEqual(self.p.report_15(30.)["menyerang"],"")

    def test_followed_ball_without_attack(self):
        self.report["wilayah_pct"] = 60
        for deep,text,sure in ((20.,"Bola lebih banyak di daerah Merah. Kontrol belum pasti.","RENDAH"),
                               (50.,"Belum ada serangan. Bola lebih banyak di tengah.","SEDANG")):
            self.p.possession.history.clear()
            for i in range(1,40):
                self.p.possession.history.append(Sample(i*.3,.3,True,True,absolute=deep if i>8 else 50.))
            r = self.p.report_15(15.)
            self.assertEqual((r["kesimpulan"],r["keyakinan"]),(text,sure))

    def test_short_attack_then_possession(self):
        self.report.update(pola="INDIKASI POSSESSION",kesimpulan="Putih terlihat menguasai bola di belakang.")
        self.attack(1,[0,0,0])
        r = self.p.report_15(15.)
        self.assertEqual(r["menyerang"],"")
        self.assertIn("Merah sempat menyerang",r["kesimpulan"])

    def test_minute_counts_seen_attacks(self):
        row = dict(laga=1,detik=15,waktu="",menit="",skor="",nama_1="",nama_2="",tim_a="Merah",tim_b="Putih",
                   warna_a="Merah",warna_b="Putih",pola="SERANGAN TERLIHAT",menyerang="Putih",keyakinan="SEDANG",
                   indeks_tempo="",jenis_tempo="",pemetaan_tim="",gelombang_a=1,gelombang_b=1)
        self.assertIn("Putih lebih sering menyerang",minute_summary([dict(row) for _ in range(4)])["kesimpulan"])


if __name__ == "__main__":
    unittest.main()
