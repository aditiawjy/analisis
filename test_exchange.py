import unittest
from types import SimpleNamespace as NS

from defense_tracker import Attack
from exchange import answering, exchange, exchange_text, turns
from match_patterns import MatchPatterns
from player_tracker import Movement
from ringkasan import exchange_verdict
from situasi import openness_text


def match(attacks,seconds=60,pauses=(),moving=.4):
    """attacks: (began, ended, key). Only the given part of the running is measured."""
    p = MatchPatterns()
    p.reset(("Merah","Putih"))
    p.tracker.orientation.confirmed = True
    still = Movement((6,6),(0,0),(0,0),(0,0),30,10,True)
    for i in range(seconds*5+1):
        t = i/5
        pause = "Dugaan replay" if any(a<t<=b for a,b in pauses) else ""
        p.samples.append((t,.2,still if i%10<10*moving and not pause else None))
        p.quality.append((t,True,True,False,pause))
        p.tempo.append((t,None if pause else 50))
    for began,ended,key in attacks:
        a = Attack(1 if key=="a" else -1,began,None,())
        a.ended,a.result,a.best = ended,"gagal",85.
        p.attacks.done.append((ended,key,"serangan",a))
    return p


# Began and ended, from the log of BAR - TOR on 28 December 2026.
REAL = [(2.3,4.6,"a"),(13.8,17.8,"b"),(24.5,26.1,"a"),(36.9,39.8,"b"),(46.,50.6,"a"),(54.8,57.,"b")]


class ExchangeTests(unittest.TestCase):
    def test_real_end_to_end_minute(self):
        p = match(REAL)
        r = exchange(p,60.)
        self.assertEqual((r["saling_serang"],r["ganti_serangan"]),("CEPAT",5))
        self.assertTrue(8<=r["jarak_serangan"]<=13)

    def test_shown_although_the_running_was_hardly_measured(self):
        r = match(REAL,moving=.4).openness()
        self.assertEqual((r["keterbukaan"],r["skor_keterbukaan"]),("Data kurang",""))
        self.assertIn("SALING SERANG CEPAT",openness_text(r))
        self.assertNotIn("/100",openness_text(r))

    def test_part_of_a_minute_is_marked(self):
        r = match(REAL,moving=1.,pauses=((25,45),)).openness()
        self.assertRegex(openness_text(r),r"SALING SERANG.*/100  \(dari 40 detik permainan\)  \(belum yakin\)")

    def test_never_called_closed(self):
        self.assertEqual(match([],moving=1.).openness()["keterbukaan"],"Tertutup")
        r = match(REAL,moving=1.).openness()
        self.assertEqual((r["keterbukaan"],r["arah_gerak"]),("Terbuka","Dua arah"))
        slow = match([(2.,5.,"a"),(25.,28.,"b"),(50.,54.,"a")],moving=1.).openness()
        self.assertEqual((slow["saling_serang"],slow["keterbukaan"]),("YA","Sedang"))

    def test_one_side_attacking_again_and_again(self):
        p = match([(5.,8.,"a"),(20.,24.,"a"),(35.,38.,"a"),(50.,54.,"a")])
        r = exchange(p,60.)
        self.assertEqual((r["saling_serang"],r["ganti_serangan"]),("TIDAK",0))
        self.assertEqual(exchange_text(r),"")
        self.assertEqual(exchange(match([(5.,8.,"a"),(20.,24.,"b")]),60.)["saling_serang"],"TIDAK")

    def test_one_team_attacking_is_not_called_both(self):
        """GER - BRA on 28 December 2026: both ran forward, only GER attacked."""
        for key,team in (("a","Merah"),("b","Putih")):
            p = match([(5.,9.,key),(30.,34.,key),(48.,52.,key)])
            p.samples = type(p.samples)((t,.2,Movement((6,6),*((4,0),(0,4))[::1 if int(t//5)%2 else -1],(0,0),30,10,True))
                                        for t,_,_ in p.samples)
            r = p.openness()
            self.assertEqual((r["menyerang_sendiri"],r["arah_gerak"],r["keterbukaan"]),(key,"Satu arah · "+team,"Sedang"))
            self.assertIn(team+" lebih banyak menyerang",openness_text(r))
            p.attacks.done.clear()
            r = p.openness(60,60.)
            self.assertEqual(r["arah_gerak"],"Dua arah")
            self.assertIn("bergantian maju, belum saling serang",openness_text(r))

    def test_unclear_ball_in_the_other_box_is_not_one_way(self):
        p = match([(5.,9.,"a"),(30.,34.,"a")])
        self.assertEqual(exchange(p,60.)["menyerang_sendiri"],"a")
        p.entries.events = [(20.,"b")]
        self.assertEqual(p.entries.origin(20.,"b",60.),"tak_pasti")
        self.assertEqual(exchange(p,60.)["menyerang_sendiri"],"")

    def test_gap_runs_from_the_last_attack_of_a_turn(self):
        r = exchange(match([(1.,3.,"a"),(15.,17.,"a"),(30.,32.,"a"),(34.,36.,"b"),(39.,41.,"a")]),60.)
        self.assertEqual((r["saling_serang"],r["jarak_serangan"]),("CEPAT",4.5))

    def test_one_long_attack_is_not_yet_one_way(self):
        p = match([(20.,24.,"a"),(28.,31.,"a")])
        self.assertEqual(exchange(p,60.)["menyerang_sendiri"],"")

    def test_ball_taken_over_at_once_is_no_attack(self):
        p = match([(5.,8.,"a"),(15.,15.,"b"),(25.,28.,"a")])
        p.attacks.done[1][3].best = 0.
        self.assertEqual(len(turns(p,0.,60.)),1)

    def test_replays_do_not_make_an_answer_slow(self):
        attacks = [(1.,4.,"a"),(34.,38.,"b"),(43.,47.,"a")]
        self.assertEqual(exchange(match(attacks,pauses=[(5.,28.)]),60.)["saling_serang"],"CEPAT")
        self.assertEqual(exchange(match(attacks),60.)["saling_serang"],"YA")

    def test_nothing_is_said_without_direction_or_play(self):
        p = match(REAL)
        p.tracker.orientation.manual = p.tracker.orientation.confirmed = False
        self.assertEqual(exchange(p,60.)["saling_serang"],"")
        self.assertEqual(exchange(match(REAL,pauses=[(20.,55.)]),60.)["saling_serang"],"")

    def test_answer(self):
        p = match([(40.,44.,"a"),(49.,52.,"b")])
        self.assertTrue(answering(p,53.,1))
        self.assertFalse(answering(p,53.,0))
        self.assertFalse(answering(p,62.,1))
        self.assertFalse(answering(match([(30.,33.,"a"),(49.,52.,"b")]),53.,1))

    def test_second_attack_in_a_row_is_no_answer(self):
        p = match([(10.,14.,"b"),(17.,20.,"a"),(36.,40.,"a")])
        self.assertTrue(answering(p,20.,0))
        self.assertFalse(answering(p,41.,0))

    def test_only_a_whole_minute_is_judged(self):
        p = match([(5.,8.,"a"),(55.,58.,"b"),(110.,114.,"a")],seconds=120,moving=1.)
        r = p.openness(120)
        self.assertEqual((r["saling_serang"],r["keterbukaan"]),("","Tertutup"))
        p = match([(46.,48.,"a"),(50.,53.,"b"),(55.,58.,"a")],moving=1.)
        self.assertEqual(p.openness(15)["saling_serang"],"")
        self.assertEqual(p.openness(60)["saling_serang"],"CEPAT")

    def test_summary_page(self):
        self.assertEqual(exchange_verdict(NS(get=lambda k,d=None:None)),"")
        text = exchange_verdict(dict(swings=["YA","CEPAT","TIDAK","TIDAK"]))
        self.assertIn("2 dari 4 menit",text)
        self.assertIn("1 di antaranya cepat",text)
        self.assertEqual(exchange_verdict(dict(swings=["TIDAK"]*5)),"")


if __name__ == "__main__":
    unittest.main()
