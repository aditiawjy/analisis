import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import by_scorer, scorer_report
from goal_chance import team_chances
from player_signals import shares, signal_text, signals, signals_list, signals_text


def player(i,name,place,team="a",**did):
    return dict(index=i,name=name,number=i,team=team,position=(place,True),keeper=place=="k",did=did,mark=6.,sure=True)


class SignalTests(unittest.TestCase):
    def setUp(self):
        self.rows = [player(1,"PICKFORD","k",tahan=3,kebobolan=1),player(9,"KANE","d",tembakan=2),player(11,"GREALISH","d"),
                     player(10,"BELLINGHAM","t"),player(4,"RICE","t"),player(5,"STONES","b")]

    def test_forwards_first_and_backs_last(self):
        part = shares(self.rows,"a")
        self.assertEqual(sorted(part,key=part.get,reverse=True)[0],9)
        self.assertEqual(min(part,key=part.get),5)
        self.assertNotIn(1,part)
        # The five whose names did not come up yet keep their part.
        self.assertAlmostEqual(part[9],8/(8+6+3+3+1+15))

    def test_players_of_a_team_never_have_more_than_the_team(self):
        found = signals(self.rows,[],dict(a=44,b=25))
        left = 1.
        for r in found.values():
            left *= 1-(r["goal"] or 0)/100
        self.assertLess(100*(1-left),44)
        self.assertEqual([r["name"] for r in found.values() if r["top"]],["KANE","GREALISH","BELLINGHAM"])

    def test_words(self):
        late = [dict(kind="salah",team="a",name="BELLINGHAM",number=10,wrong=3,change=-.7),dict(kind="naik",team="a",name="KANE",number=9,wrong=0,change=.5)]
        found = signals(self.rows,late,dict(a=44))
        self.assertEqual(signal_text(found[1]),"TAHAN 3/4")
        self.assertRegex(signal_text(found[9]),r"^GOL \d+%  NAIK \+0,5$")
        self.assertRegex(signal_text(found[10]),r"^GOL \d+%  SALAH 3x$")
        self.assertIn("ENG KANE",signals_text(found,dict(a="ENG",b="BEL")))
        self.assertTrue(signals_list(found,"a").startswith("KANE (9) "))

    def test_no_chance_without_clock_or_names(self):
        found = signals(self.rows,None,team_chances(dict(menit="",skor="0-0")))
        self.assertEqual((signal_text(found[9]),signals_text(found,dict(a="A",b="B")),signals_list(found,"a")),("","",""))

    def test_chances_follow_the_colours_not_the_board(self):
        row = dict(menit="60:00",skor="0-0",nama_1="ENG",nama_2="BEL",tim_a="BEL",tembakan_a_laga="0",tembakan_b_laga="8")
        found = team_chances(row)
        self.assertGreater(found["b"],found["a"])

    def test_scorer_is_looked_up_before_the_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(Path(folder)/"x_15s.csv","w",newline="",encoding="utf-8") as file:
                out = csv.DictWriter(file,("laga","tim_a","tim_b","sinyal_gol_a","sinyal_gol_b","pemain_gol_a","pemain_gol_b"))
                out.writeheader()
                for i in range(6):
                    out.writerow(dict(laga=1,tim_a="ENG",tim_b="BEL",sinyal_gol_b="",pemain_gol_b="",pemain_gol_a="H. KANE (9) 1" if i>3 else "",
                                      sinyal_gol_a="GREALISH (11) 9; H. KANE (9) 8; RICE (4) 2; SAKA (7) 1" if i<4 else "H. KANE (9) 20"))
            found = by_scorer(folder)
        self.assertEqual(found,[(2,4)])
        self.assertIn("1 dari 1 gol",scorer_report(found))


if __name__=="__main__":
    unittest.main()
