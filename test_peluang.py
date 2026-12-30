import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import collect, report
from chance_tracker import ChanceTracker, GoalWatch, chance_text, goal_text, level
from defense_tracker import Attack
from match_patterns import MatchPatterns
from monitor_video import AnalysisLogger, ScoreTracker


def patterns():
    p = MatchPatterns()
    p.reset(("Merah","Putih"))
    return p


def attack(p,t,key="a",result="masuk",defenders=None):
    a = Attack(1,t-5,None,())
    a.result,a.ended = result,t
    a.entered = t if result=="masuk" else None
    a.ahead = [(t,defenders)] if defenders is not None else []
    p.attacks.done.append((t,key,"serangan",a))


def play(p,start,end,playing=True):
    for t in range(start,end+1):
        p.chances.observe(p,t,playing)


class ChanceTests(unittest.TestCase):
    def setUp(self):
        self.p = patterns()

    def level(self,now,key="a"):
        return self.p.chances.stats(now)[f"peluang_{key}"]

    def test_unknown_until_enough_play_was_seen(self):
        play(self.p,0,20)
        self.assertEqual(self.level(20),"")
        play(self.p,21,40)
        self.assertEqual((self.level(40),self.level(40,"b")),("RENDAH","RENDAH"))

    def test_unknown_while_the_direction_is_in_doubt(self):
        play(self.p,0,40)
        self.p.tracker.orientation.manual = False
        play(self.p,41,45)
        self.assertEqual(self.level(45),"")

    def test_pressure_rises_and_fades(self):
        play(self.p,0,40)
        attack(self.p,40)
        play(self.p,41,42)
        self.assertEqual(self.level(42),"RENDAH")
        self.p.shots.done.append((43,"a",12.))
        play(self.p,43,44)
        self.assertEqual(self.level(44),"SEDANG")
        attack(self.p,46)
        play(self.p,45,47)
        self.assertEqual((self.level(47),self.level(47,"b")),("TINGGI","RENDAH"))
        play(self.p,48,140)
        self.assertEqual(self.level(140),"RENDAH")

    def test_repeated_attacks_and_few_defenders_count_more(self):
        play(self.p,0,40)
        attack(self.p,40,defenders=2)
        attack(self.p,40,"b",defenders=6)
        play(self.p,41,41)
        a,b = self.p.chances.shown(41)
        self.assertGreater(a,b+.4)
        for t in (42,43):
            attack(self.p,t,"b","gagal")
        play(self.p,42,44)
        self.assertGreater(self.p.chances.shown(44)[1],2.5)

    def test_one_entry_seen_twice_counts_once(self):
        play(self.p,0,40)
        attack(self.p,40)
        self.p.entries.events.append((39.5,"a"))
        self.p.entries.origins[39.5] = [(),0]
        play(self.p,41,41)
        self.assertLess(self.p.chances.shown(41)[0],1.01)
        self.p.entries.events.append((30,"a"))
        self.p.entries.origins[30] = [(),0]
        play(self.p,42,42)
        self.assertGreater(self.p.chances.shown(42)[0],1.5)

    def test_past_signs_do_not_change_afterwards(self):
        play(self.p,0,60)
        attack(self.p,50)
        self.p.shots.done.append((50,"a",10.))
        self.assertEqual(self.level(55),"RENDAH")

    def test_screen_text(self):
        play(self.p,0,10)
        self.assertIn("belum cukup terbaca",chance_text(self.p,("Merah","Putih"),10)[0])
        play(self.p,11,40)
        attack(self.p,40)
        self.p.shots.done.append((40,"a",10.))
        play(self.p,41,41)
        # The points stay in the log only; the screen names weak spots instead.
        self.assertEqual((self.level(41),self.level(41,"b")),("SEDANG","RENDAH"))
        self.p.weak.conceded(10,"b")
        self.p.weak.conceded(20,"b")
        self.p.weak.remember(self.p,42)
        self.assertEqual(chance_text(self.p,("Merah","Putih"),42)[1],"SINYAL")
        self.p.weak.remember(self.p,51)
        self.assertEqual(chance_text(self.p,("Merah","Putih"),51),
                         ("TITIK LEMAH:  Putih kiper  ·  Merah belum terbaca","SEDANG"))


class GoalTests(unittest.TestCase):
    def setUp(self):
        self.p,self.board = patterns(),ScoreTracker()
        self.board.names = "ARG","ENG"
        self.board.score = 0,0
        self.watch = GoalWatch(self.board)

    def score(self,pair,now):
        for i in range(2):
            self.board.observe(pair,now=now+i)
        return self.watch.poll(self.p,now+2)

    def test_goal_uses_the_sign_before_the_celebration(self):
        play(self.p,0,50)
        attack(self.p,50)
        self.p.shots.done.append((50,"a",10.))
        play(self.p,51,69)
        attack(self.p,70)               # the goal, then 10 s of celebration
        play(self.p,70,80)
        self.p.paused = "Dugaan replay"
        play(self.p,81,100,False)
        self.p.board_order = 1
        row = self.score((1,0),100)
        self.assertEqual((row["pencetak"],row["tim"],row["detik_sebelum_papan"]),("ARG","a",32))
        self.assertEqual((row["peluang_a_15d"],row["peluang_a_30d"]),("SEDANG","RENDAH"))
        self.assertIn("GOL ARG!  Skor 1-0.  Titik lemah ENG sebelum gol: belum terbaca.",goal_text(row))
        self.assertEqual(self.p.chances.shown(102)[0],0)

    def earlier_break(self):
        """GER-POL, 88th minute: an old attack by a and a replay, then b scores."""
        play(self.p,0,39)
        attack(self.p,40)
        play(self.p,40,79)
        self.p.paused = "Dugaan replay"
        play(self.p,80,84,False)
        self.p.paused = ""
        play(self.p,85,114)
        attack(self.p,115,"b")
        play(self.p,115,117)
        self.p.paused = "Di luar lapangan"
        play(self.p,118,126,False)

    def test_earlier_replay_is_not_the_celebration(self):
        self.earlier_break()
        row = self.score((1,0),126)
        self.assertEqual((row["tim"],row["detik_sebelum_papan"]),("",13))
        self.assertEqual([k for _,k,_ in self.p.shots.done],["b"])

    def test_known_scorer_ignores_the_other_team(self):
        self.earlier_break()
        attack(self.p,117)
        self.p.board_order = -1
        row = self.score((1,0),126)
        self.assertEqual((row["tim"],row["detik_sebelum_papan"]),("b",13))
        self.assertEqual([k for _,k,_ in self.p.shots.done],["b"])
        # Nobody saw the shot, so who took the ball into the box need not be the scorer.
        self.assertEqual(self.p.form.unseen_goals,{(115,"b"):128})

    def test_celebration_followed_by_a_replay_is_one_break(self):
        play(self.p,0,69)
        attack(self.p,70)
        play(self.p,70,72)
        self.p.paused = "Di luar lapangan"
        play(self.p,73,80,False)
        self.p.paused = ""
        play(self.p,81,85)
        self.p.paused = "Dugaan replay"
        play(self.p,86,95,False)
        self.assertEqual(self.score((1,0),95)["detik_sebelum_papan"],27)

    def test_celebration_and_replays_of_a_whole_minute(self):
        # CZE-ITA, 87th minute: the board returned 59 s after the goal.
        play(self.p,0,39)
        attack(self.p,40,"b")
        play(self.p,40,41)
        self.p.paused = "Dugaan replay"
        play(self.p,42,91,False)
        self.p.paused = ""
        play(self.p,92,103)
        self.p.board_order = 1
        row = self.score((0,1),103)
        self.assertEqual((row["tim"],row["detik_sebelum_papan"]),("b",65))

    def test_break_after_an_earlier_shot_does_not_claim_the_goal(self):
        # CRO-NOR, 23rd minute: a shot wide, the goal kick, then Haaland scored 52 s later.
        play(self.p,0,55)
        self.p.shots.done.append((55,"a",14.))
        self.p.paused = "Dugaan replay"
        play(self.p,57,69,False)
        self.p.paused = ""
        play(self.p,70,107)
        self.p.shots.done.append((108,"a",12.))
        self.p.results.results.update({(55,"a"):"melenceng",(108,"a"):"tak_jelas"})
        play(self.p,108,112)
        self.p.paused = "Di luar lapangan"
        play(self.p,113,113,False)
        self.p.board_order = -1
        self.assertEqual(self.score((0,1),113)["detik_sebelum_papan"],7)
        self.assertEqual(self.p.results.results,{(55,"a"):"melenceng",(108,"a"):"gol"})

    def test_each_goal_once_and_order_of_the_board(self):
        play(self.p,0,40)
        self.p.board_order = -1
        self.assertEqual(self.score((0,1),40)["tim"],"a")
        self.assertIsNone(self.watch.poll(self.p,50))
        self.assertEqual(self.score((0,2),60)["pencetak"],"ENG")

    def test_unknown_team_and_corrected_scores(self):
        play(self.p,0,40)
        row = self.score((1,0),40)
        self.assertEqual((row["tim"],row["pencetak"]),("","ARG"))
        self.board.score = 3,0          # a corrected reading, not a goal
        self.assertIsNone(self.watch.poll(self.p,60))
        self.board.reset()
        self.assertIsNone(self.watch.poll(self.p,61))
        self.board.score = 2,2
        self.assertIsNone(self.watch.poll(self.p,62))

    def test_goal_file(self):
        play(self.p,0,40)
        with tempfile.TemporaryDirectory() as folder:
            with AnalysisLogger(str(Path(folder)/"x.csv")) as logger:
                logger.write_goal(self.score((1,0),40))
                logger.write_goal(self.score((1,1),60))
            with (Path(folder)/"x_gol.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([(r["skor"],r["laga"]) for r in rows],[("1-0","1"),("1-1","1")])


class CheckTests(unittest.TestCase):
    def write(self,path,rows):
        with path.open("w",newline="",encoding="utf-8") as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_sign_is_matched_with_the_goal_that_followed(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            row = lambda t,a,b="RENDAH",pola="X",laga=1:dict(waktu=t,pola=pola,laga=laga,peluang_a=a,peluang_b=b)
            self.write(folder/"m_15s.csv",[row("23:59:30","TINGGI"),row("23:59:45","SEDANG"),row("00:00:20","RENDAH"),
                                          row("00:00:35","TINGGI",pola="JEDA"),row("00:00:50",""),row("23:59:45","TINGGI",laga=2)])
            self.write(folder/"m_gol.csv",[dict(waktu="00:00:40",laga=1,detik_sebelum_papan=15)])
            self.write(folder/"lama_15s.csv",[dict(waktu="10:00:00",pola="X")])
            signs,goals,logs = collect(folder)
        self.assertEqual((signs,len(goals),logs),
                         ([("TINGGI",True),("SEDANG",True),("RENDAH",False),("TINGGI",False)],1,1))
        self.assertIn("Belum bisa disimpulkan",report(signs,goals,logs))

    def test_verdicts(self):
        low = [("RENDAH",i<5) for i in range(100)]
        self.assertIn("memang lebih sering",report(low+[("TINGGI",i<8) for i in range(20)],[0]*120,9))
        self.assertIn("tidak lebih sering",report(low+[("TINGGI",i<1) for i in range(20)],[0]*120,9))
        self.assertIn("masih kasar",report(low+[("TINGGI",i<8) for i in range(20)],[0]*40,9))
        self.assertIn("Belum ada data",report([],[],0))

    def test_levels(self):
        self.assertEqual([level(v) for v in (None,0,1.2,2.5)],["","RENDAH","SEDANG","TINGGI"])


if __name__ == "__main__":
    unittest.main()
