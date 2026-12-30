import json
import unittest

from big_chances import alone, big_chance_stats, big_chance_text, big_save_text
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from test_goal_pattern import MEN, play, stay, told


NAMES = dict(a="FRA",b="POR")
RUN = dict(jenis="LARI SENDIRI",sisi="tengah",bek_depan=0.,jarak=12.,samping=3.)


class AloneTests(unittest.TestCase):
    def test_only_the_keeper_is_left(self):
        self.assertTrue(alone(RUN))
        self.assertTrue(alone({k:v for k,v in RUN.items() if k not in ("jarak","samping")}))    # from an older file
        for change in (dict(bek_depan=1.),dict(bek_depan=None),dict(jarak=27.),dict(samping=18.),dict(jenis="UMPAN SILANG"),dict(jenis="SEPAK POJOK")):
            self.assertFalse(alone({**RUN,**change}),change)
        self.assertFalse(alone(None))

    def test_the_story_of_a_run_past_everybody(self):
        run = [(0,60,34),(10,91,34)]
        beaten = told(play(run,MEN,[stay(70,30),stay(71,38),stay(69,34),stay(101,34)]),9.8)
        self.assertEqual((beaten["samping"],alone(beaten)),(0.,True))
        self.assertAlmostEqual(beaten["jarak"],14.,delta=2.5)
        guarded = told(play(run,MEN,[stay(95,30),stay(96,38),stay(97,34),stay(101,34)]),9.8)
        self.assertFalse(alone(guarded))


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.p = p = MatchPatterns()
        p.form.keeper = lambda key:{"a":"MAIGNAN","b":"D. COSTA"}[key]
        p.form.name = lambda i:("GRIEZMANN","MBAPPE")[i]
        for t,kind in ((10.,"ditepis"),(20.,"ditangkap"),(30.,"gol"),(40.,"melenceng")):
            p.story.done[t,"a"] = dict(RUN)
            p.results.results[t,"a"] = kind
            p.form.shooters[t,"a"] = 0
        p.story.done[50.,"b"] = dict(RUN,bek_depan=2.)
        p.results.results[50.,"b"] = "ditepis"

    def test_who_won(self):
        self.assertEqual(big_chance_text(self.p,NAMES),"SATU LAWAN SATU DENGAN KIPER:  FRA 4x: 1 gol, "
                         "2 digagalkan kiper D. COSTA (GRIEZMANN 2x), 1 melenceng, diblok, atau belum jelas")
        found = big_chance_stats(self.p,25.)
        self.assertEqual([found[f"satu_lawan_satu{k}_a_laga"] for k in ("","_gol","_digagalkan")],[2,0,2])
        self.assertEqual(found["satu_lawan_satu_b_laga"],0)
        self.assertEqual(big_chance_text(MatchPatterns(),NAMES),"")

    def test_a_goal_only_the_board_showed(self):
        self.p.story.done[60.,"b"] = dict(RUN)
        self.p.story.goals.append((60.,"b",self.p.story.done[60.,"b"]))
        self.assertIn("POR 1x: 1 gol",big_chance_text(self.p,NAMES))

    def test_the_message(self):
        say = lambda now:big_save_text(self.p,now,NAMES)
        self.p.story.done[70.,"a"] = dict(RUN)
        self.p.results.results[70.,"a"] = "ditepis"
        self.p.form.shooters[70.,"a"] = 1
        self.p.results.told = 73.,"a","ditepis"
        self.assertEqual(say(74.),"PELUANG BESAR GAGAL!  MBAPPE satu lawan satu, ditepis kiper D. COSTA")
        self.assertEqual(say(90.),"")
        self.p.results.told = 73.,"b","ditepis"     # defenders were left there
        self.assertEqual(say(74.),"")
        self.p.results.told = None
        self.assertEqual(say(74.),"")

    def test_kept_after_a_restart(self):
        self.p.form.shooters.clear()            # nobody was named here
        new,data = MatchPatterns(),json.loads(json.dumps(snapshot(self.p)))
        restore(new,data,100.,swapped=True)
        found = big_chance_stats(new,999.)
        self.assertEqual((found["satu_lawan_satu_b_laga"],found["satu_lawan_satu_digagalkan_b_laga"]),(4,2))


if __name__=="__main__":
    unittest.main()
