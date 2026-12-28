import unittest

from attack_grade import quality_text
from keeper_grade import exposed, keeper_grade
from ringkasan import keeper_verdict, keepers_seen
from test_attack_grade import match


def shots(p,kinds,key="a"):
    for t,kind in enumerate(kinds,10):
        p.shots.done.append((float(t),key,12.))
        p.results.results[float(t),key] = kind
    return p


class KeeperTests(unittest.TestCase):
    def test_verdicts(self):
        for figures,word in (((0,0),""),((1,0),""),((0,1),""),((0,0,2),""),((0,2),"BIASA"),((0,3),"BAGUS"),((1,3),"BAGUS"),((1,2),"BIASA"),
                             ((2,0),"JELEK"),((2,1,1),"JELEK"),((2,1,2),"BIASA"),((3,3),"JELEK"),((0,0,5),"BIASA")):
            self.assertEqual(keeper_grade(*figures)[0],word,figures)

    def test_goals_behind_a_beaten_defence_are_not_his(self):
        self.assertEqual(keeper_grade(2,0,0,1)[0],"BIASA")
        self.assertEqual(keeper_grade(3,0,0,1)[0],"JELEK")
        self.assertIn("1 gol karena bek dilewati",keeper_grade(2,0,0,1)[1])
        goals,beaten = [(20.,1),(50.,1),(80.,1),(90.,0)],[(16.,1),(40.,1),(82.,1),(89.,1)]
        self.assertEqual((exposed(goals,beaten,1,100),exposed(goals,beaten,1,60),exposed(goals,beaten,0,100)),(2,1,0))

    def test_verdict_does_not_come_and_go(self):
        self.assertEqual(keeper_grade(2,4,before="BAGUS")[0],"BAGUS")
        self.assertEqual(keeper_grade(0,2,before="BAGUS")[0],"BIASA")      # a save that turned out to be none
        self.assertEqual(keeper_grade(2,1,before="BAGUS")[0],"JELEK")
        self.assertEqual(keeper_grade(3,4,before="JELEK")[0],"JELEK")
        self.assertEqual(keeper_grade(3,5,before="JELEK")[0],"BIASA")
        self.assertEqual([keeper_grade(0,0,n,before="BIASA")[0] for n in (2,1)],["BIASA",""])

    def test_report_names_the_keeper_who_faced_the_shots(self):
        p = shots(match(),("ditangkap","ditepis","ditepis","melenceng"))
        columns = p.quality_report(100)[0]
        self.assertEqual((columns["kiper_nilai_a"],columns["kiper_nilai_b"]),("","BAGUS"))
        self.assertIn("KIPER:  ESP BAGUS (0 gol dari 3 tembakan ke kiper, 3 diselamatkan)",quality_text(columns,("ARG","ESP")))
        self.assertEqual([signs for signs,_ in p.weak.judge(p,100)],[None,[]])

    def test_the_games_own_count_comes_first(self):
        """ROM - FCB on 28 December 2026: 1-0 with four shots on target by FCB, of which none was seen."""
        p = match()
        p.count_saves({"a":1,"b":4},(1,0),1,10.)
        self.assertEqual(p.saved[0],((0,4),(1,0)))
        self.assertEqual([word for word,_ in p.keeper_report(100)],["BAGUS",""])
        p.count_saves({"a":1,"b":4},(1,0),1,70.)
        p.count_saves({"a":1,"b":4},(1,1),1,85.)        # a goal of which the shot was missed takes no save away
        self.assertEqual(p.saved[0],((1,4),(1,0)))
        p.count_saves({"a":4,"b":1},(0,1),-1,100.)       # the teams turned out to be the other way round
        self.assertEqual(p.saved[0],((1,0),(0,4)))

    def test_scoreboard_that_follows_later(self):
        p = match()
        p.count_saves({"a":3,"b":0},(0,0),1,10.)        # the panel has the goal already
        p.count_saves({"a":3,"b":0},(1,0),1,25.)
        self.assertEqual(p.saved[0],((0,0),(1,2)))
        self.assertEqual(p.keeper_report(100)[1][0],"BIASA")

    def test_a_count_that_was_read_wrongly(self):
        p = match()
        for t,n in ((10.,8),(80.,8),(95.,3)):
            p.count_saves({"a":n,"b":0},(0,0),1,t)
        self.assertEqual(p.saved[0][1],(0,3))

    def test_goals_from_before_watching(self):
        p = shots(match(),("ditangkap","ditepis"))
        p.board = 3,0,80
        word,why = p.keeper_report(100)[1]
        self.assertEqual(word,"BIASA")
        self.assertIn("3 gol lain tidak ditonton",why)
        self.assertEqual(keeper_grade(0,0,0,0,"",3)[0],"")      # nobody saw what he did
        p.count_saves({"a":5,"b":0},(3,0),1,100.)
        self.assertEqual(p.keeper_report(100)[1],("JELEK","3 gol dari 5 tembakan ke kiper, 2 diselamatkan"))

    def test_a_goal_that_was_taken_back(self):
        p = match(goals=[(10,"b"),(20,"b")])
        self.assertEqual(p.keeper_report(100)[1][0],"JELEK")
        p.board = 1,0,30
        self.assertEqual(p.keeper_report(100)[1][0],"")

    def test_summary(self):
        rows = [dict(kiper_nilai_a="BAGUS",kiper_alasan_a="0 gol",kiper_nilai_b="BIASA",kiper_alasan_b="x")]
        self.assertEqual(keeper_verdict(dict(names=("ROM","FCB"),keepers=keepers_seen(rows))),"Kiper ROM bagus: 0 gol.")
        self.assertEqual(keeper_verdict(dict(names=("ROM","FCB"),keepers=keepers_seen([{}]))),"")


if __name__ == "__main__":
    unittest.main()
