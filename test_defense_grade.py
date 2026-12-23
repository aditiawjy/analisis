import unittest
from types import SimpleNamespace as NS

from defense_grade import DefenceRecord, defence_grades, grade, grade_text
from match_patterns import MatchPatterns
from ringkasan import defence_verdict, grade_seen


CROWD = [(60,10+5*i) for i in range(8)]     # enough people elsewhere on the pitch


class LostBallTests(unittest.TestCase):
    def setUp(self):
        self.r = DefenceRecord()

    def play(self,touches,direction=1,t=10.,step=.2):
        """touches: team and metres from the goal of team a, or None."""
        for i,p in enumerate(touches):
            team,x = p or (None,None)
            ball = None if x is None else ((x if direction==1 else 105-x),30)
            self.r.observe(t+i*step,team,ball,[],[],direction)
        return [i for _,i in self.r.losses]

    def test_defence_loses_the_ball_in_its_own_third(self):
        held,won = [(0,22+i) for i in range(7)],[(1,28)]*4
        for way in (1,-1):
            self.r = DefenceRecord()
            self.assertEqual(self.play(held+won,way),[0])

    def test_the_other_team_at_its_own_end(self):
        self.assertEqual(self.play([(1,82)]*7+[None]*3+[(0,78)]*4),[1])

    def test_no_loss(self):
        cases = dict(duel=[(0,22)]*2+[(1,22)]*4,
                     one_touch=[(0,22)]*7+[(1,24)],
                     midfield=[(0,50)]*7+[(1,50)]*4,
                     long_clearance=[(0,22)]*7+[None]*5+[(1,70)]*4,
                     long_ago=[(0,22)]*7+[None]*20+[(1,24)]*4,
                     attack_goes_on=[(1,22)]*8)
        for name,touches in cases.items():
            with self.subTest(name):
                self.r = DefenceRecord()
                self.assertEqual(self.play(touches),[])

    def test_counted_once_and_never_across_a_pause(self):
        self.play([(0,22)]*7+[(1,24)]*12)
        self.assertEqual(len(self.r.losses),1)
        self.r = DefenceRecord()
        self.play([(0,22)]*7)
        self.r.observe(11.5,None,None,[],[],1,True)
        self.play([(1,24)]*4,t=12)
        self.assertEqual(self.r.losses,[])


class FreeAttackerTests(unittest.TestCase):
    def free(self,players,people=None,ball=(95,20),n=6,direction=1):
        r = DefenceRecord()
        for i in range(n):
            r.observe(10+.17*i,None,ball,players,(people or [])+[p[1:] for p in players]+CROWD,direction)
        return [i for _,i in r.free]

    def test_alone_in_the_box(self):
        players = [(0,94,34),(1,90,45),(1,97,20)]
        self.assertEqual(self.free(players),[1])
        self.assertEqual(self.free([(0,11,34),(1,15,45)],ball=(10,20),direction=-1),[1])

    def test_marked_by_someone_whose_shirt_was_not_recognised(self):
        self.assertEqual(self.free([(0,94,34),(1,90,45)],people=[(95.5,35)]),[])

    def test_not_free(self):
        self.assertEqual(self.free([(0,94,34),(1,96,35)]),[])               # marked
        self.assertEqual(self.free([(0,80,34),(1,90,45)]),[])               # outside the box
        self.assertEqual(self.free([(0,94,34),(1,90,45)],ball=(50,20)),[])  # the ball is far away
        self.assertEqual(self.free([(0,94,34),(1,90,45)],n=3),[])           # only a moment
        self.assertEqual(self.free([(0,94,34),(1,90,45)],direction=None),[])


class GradeTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(grade(3,3,3,2,2)[0],"")            # too few attacks
        self.assertEqual(grade(8,6,3,0,0)[0],"RAPUH")
        self.assertEqual(grade(8,4,0,2,4)[0],"RAPUH")
        self.assertEqual(grade(8,6,0,0,0)[0],"BIASA")       # one sign is not enough
        self.assertEqual(grade(10,3,1,0,1)[0],"KUAT")
        self.assertEqual(grade(10,3,0,3,0)[0],"BIASA")
        self.assertEqual(grade(20,10,2,2,2)[0],"BIASA")     # a long match adds up, not a weak defence

    def test_figures_of_the_rival_judge_the_defence(self):
        stats = dict(serangan_dicoba_a=8,serangan_masuk_a=7,tembakan_a_laga=4,
                     serangan_dicoba_b=5,serangan_masuk_b=1,tembakan_b_laga=0,
                     bola_hilang_belakang_a=0,bola_hilang_belakang_b=1,
                     lawan_bebas_di_kotak_a=0,lawan_bebas_di_kotak_b=0)
        a,b = defence_grades(stats)
        self.assertEqual((a[0],b[0]),("KUAT","RAPUH"))
        self.assertEqual(grade_text("NED",b),"Pertahanan NED: RAPUH  ·  7 dari 8 serangan lawan masuk kotak, "
                                             "4 tembakan lawan, 1 kali kehilangan bola di belakang")
        self.assertEqual(grade_text("NED",("",[])),"Pertahanan NED: belum cukup data")

    def test_summary_page(self):
        def row(tried,entered,shots,lost):
            return dict(serangan_dicoba_b=tried,serangan_masuk_b=entered,tembakan_b_laga=shots,
                        bola_hilang_belakang_a=lost,lawan_bebas_di_kotak_a="0")
        found = grade_seen([row("3","2","1","0"),row("4","3","2","1"),row("0","0","0","0"),row("4","3","1","1")],"a")
        self.assertEqual(found,grade(8,6,3,2,0))
        self.assertEqual(found[0],"RAPUH")
        text = defence_verdict(dict(grades=[found,("BIASA",[])],names=("NED","ENG")))
        self.assertTrue(text.startswith("Pertahanan NED rapuh: 6 dari 8"))
        self.assertNotIn("ENG",text)
        self.assertIsNone(grade_seen([{}],"a"))


class AppTests(unittest.TestCase):
    def test_waits_for_a_settled_direction(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        mode = p.tracker.orientation
        for sure in (False,True):
            mode.manual,mode.settled,mode.conflict = False,sure,False
            p.tracker.direction = 1
            for i in range(12):
                team,x = (0,24) if i<8 else (1,26)
                p.possession.history.append(NS(time=10+i/5,seen=True,absolute=x,lateral=30))
                p.follow_mistakes(team,10+i/5,False)
            self.assertEqual([i for _,i in p.mistakes.losses],[0] if sure else [])
        self.assertEqual(p.mistakes.stats(99)["bola_hilang_belakang_a"],1)


if __name__ == "__main__":
    unittest.main()
