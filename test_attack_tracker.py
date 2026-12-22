import unittest
from types import SimpleNamespace as NS

import ringkasan
from dashboard import attack_text
from defense_tracker import AttackTracker, verdict
from test_ringkasan import row


class AttackTests(unittest.TestCase):
    def setUp(self):
        view = NS(ground=lambda x,y:(x,y))
        self.feet = []
        self.t = NS(teams=("A","B"),direction=1,body=NS(pitch=NS(view=view)),visible=((1,),(1,)),
                    orientation=NS(manual=False,confirmed=True,conflict=False),feet=lambda:self.feet)
        self.a = AttackTracker()
        self.now = 0.

    def feed(self,path,touch=0,lateral=34,entry=None,stop=False):
        for x in path:
            self.now += .25
            sample = NS(seen=x is not None,absolute=x,lateral=lateral)
            self.a.observe(self.t,sample,touch,entry,self.now,stop)

    def stats(self):
        self.feed([52]*14,None)
        return self.a.stats(self.now)

    def test_entry_records_time_and_defenders_ahead(self):
        self.feet = [(1,95,30),(1,98,40),(1,70,34),(0,96,34)]
        self.feed(range(50,95,4))
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_masuk_a"]),(1,1))
        self.assertTrue(1<=s["detik_ke_kotak_a"]<=3)
        self.assertEqual(s["bek_menghadang_a"],2)
        self.assertEqual(s["serangan_dicoba_b"],0)

    def test_other_direction_belongs_to_other_team(self):
        self.feed(range(55,8,-4),1)
        s = self.stats()
        self.assertEqual((s["serangan_masuk_b"],s["serangan_dicoba_a"]),(1,0))

    def test_attack_driven_back_is_a_failure(self):
        self.feed([55,60,65,70,74,76,72,66,58,54])
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_masuk_a"]),(1,0))
        self.assertEqual(s["detik_ke_kotak_a"],"")

    def test_interception_ends_the_attack(self):
        self.feed([55,60,65,70,74,76])
        self.feed([76,77,78,79,80,80],1)
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_masuk_a"]),(1,0))

    def test_own_possession_and_goal_kick_are_not_attacks(self):
        self.feed([55,60,65,70,74,78,82,86,90,92],1)
        self.feed([52]*4,1)
        self.feed([100]*6+[90,80,70,60,50],None)
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_dicoba_b"]),(0,0))

    def test_interrupted_attack_is_kept_apart(self):
        self.feed([55,60,65,70,74,76])
        self.feed([None],None,stop=True)
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_putus_a"]),(0,1))
        self.feed([55,60,65,70,74,76])
        self.a.interrupt(self.now)
        self.assertEqual(self.stats()["serangan_putus_a"],2)

    def test_replay_after_an_entry_is_not_a_second_attack(self):
        self.feed(range(50,96,5))
        self.feed([None],None,stop=True)
        self.feed([86,88,90,92,94],entry=1)
        s = self.stats()
        self.assertEqual((s["serangan_dicoba_a"],s["serangan_masuk_a"]),(1,1))

    def test_single_stray_ball_does_not_start_an_attack(self):
        self.feed([52,52,85,52,52])
        self.assertEqual(self.stats()["serangan_dicoba_a"],0)

    def test_entry_while_still_in_the_box_counts_once(self):
        self.feed(range(50,96,5))
        self.feed([95,93,95,86,84,90,94,95])
        self.assertEqual(self.stats()["serangan_dicoba_a"],1)

    def test_side_waits_until_direction_is_known(self):
        self.t.orientation.confirmed = False
        self.feed(range(50,96,5))
        self.assertEqual(self.stats()["serangan_dicoba_a"],0)
        self.t.orientation.confirmed = True
        self.assertEqual(self.stats()["serangan_masuk_a"],1)

    def test_verdict_needs_three_attacks(self):
        self.assertEqual(verdict(2,2,5,1),"")
        self.assertEqual(verdict(5,4,7,2),"MUDAH")
        self.assertEqual(verdict(5,4,14,2),"SEDANG")
        self.assertEqual(verdict(6,1,7,2),"SULIT")

    def test_text_on_the_dashboard(self):
        s = self.a.stats(0)
        self.assertIn("A belum ada serangan",attack_text(s,["A","B"]))
        s.update(serangan_dicoba_a=5,serangan_masuk_a=4,detik_ke_kotak_a=7.2,daya_tembus_a="MUDAH")
        self.assertIn("A 4 dari 5 serangan, 7 detik = MUDAH",attack_text(s,["A","B"]))
        s.update(daya_tembus_a="")
        self.assertIn("belum cukup data",attack_text(s,["A","B"]))


class SummaryTests(unittest.TestCase):
    def rows(self,tried,entered):
        return [row(i,**{f"serangan_{f}_{k}":str(v[i] if k=="a" else 0)
                         for f,v in (("dicoba",tried),("masuk",entered)) for k in "ab"},
                    **{f"{f}_{k}":"6" if k=="a" and entered[i] else ""
                       for f in ("detik_ke_kotak","bek_menghadang") for k in "ab"})
                for i in range(len(tried))]

    def test_page_names_the_weak_defence_across_a_restart(self):
        rows = self.rows([1,2,3,0,1],[1,2,2,0,1])
        for r in rows:
            r["bek_menghadang_a"] = "2"
        d = ringkasan.analyse(rows)
        self.assertEqual(d["attacks"][0][:3],[4,3,6])
        self.assertEqual(ringkasan.defence_verdict(d),"Pertahanan Putih mudah ditembus.")
        self.assertIn("3 dari 4",ringkasan.page(rows))

    def test_older_log_still_makes_a_page(self):
        html = ringkasan.page([row(i) for i in range(8)])
        self.assertNotIn("Serangan sampai ke kotak",html)
        self.assertNotIn("ditembus",html)


if __name__ == "__main__":
    unittest.main()
