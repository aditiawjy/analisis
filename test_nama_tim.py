import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import by_team, team_report
from chance_tracker import GoalWatch
from match_patterns import MatchPatterns
from monitor_video import ScoreTracker


class NameTests(unittest.TestCase):
    """Which shirt colour belongs to which name on the board."""
    def setUp(self):
        self.p,self.b = MatchPatterns(),ScoreTracker()
        self.tracker = self.p.tracker
        self.tracker.teams = "Merah","Putih"
        self.tracker.orientation.settled = True
        self.b.names = "BUL","CRI"
        self.now = 100.

    def watch(self,clock,direction,seconds=20):
        minute,second = map(int,clock.split(":"))
        self.tracker.direction = direction
        for _ in range(seconds):
            self.now += 1
            self.b.clock,self.b.clock_seen,self.b._clock_seconds = clock,self.now,60*minute+second
            self.b.observe_sides(self.p,self.now)
        return self.b.team_source(self.p)

    def test_first_name_attacks_right_and_after_the_break_left(self):
        for clock,direction,order in (("20:00",1,1),("20:00",-1,-1),("70:00",1,-1),("70:00",-1,1)):
            self.b.sides.clear()
            self.assertEqual(self.watch(clock,direction),(order,"Sisi lapangan"),(clock,direction))

    def test_both_halves_agree(self):
        self.watch("40:00",1)
        self.assertEqual(self.watch("60:00",-1)[0],1)
        self.assertEqual(len(self.b.sides),1)

    def test_nothing_near_the_break_or_while_unsure(self):
        for clock in ("00:20","44:30","46:19","50:00","97:00"):
            self.assertEqual(self.watch(clock,1),(None,""),clock)
        self.tracker.orientation.settled = False
        self.assertEqual(self.watch("20:00",1),(None,""))
        self.tracker.orientation.settled = True
        self.tracker.orientation.conflict = True
        self.assertEqual(self.watch("20:00",1),(None,""))
        self.tracker.orientation.conflict = False
        self.p.paused = "Dugaan replay"
        self.assertEqual(self.watch("20:00",1),(None,""))

    def test_opened_right_after_the_break(self):
        self.assertEqual(self.watch("46:19",-1,12),(None,""))
        self.assertEqual(self.watch("50:00",-1,8),(None,""))
        self.assertEqual(self.watch("52:01",-1,2),(1,"Sisi lapangan"))

    def test_added_time_is_not_taken_for_the_second_half(self):
        self.watch("46:19",1)
        self.assertEqual(self.watch("45:10",-1,3),(None,""))    # the clock went back: that was the first half
        self.assertEqual(self.watch("52:01",-1,5),(None,""))
        self.setUp()
        self.watch("46:19",1)
        self.now += 60                                          # nothing seen for a minute, perhaps the break
        self.assertEqual(self.watch("52:01",-1,5),(None,""))

    def test_players_are_read_again_for_every_match(self):
        with tempfile.TemporaryDirectory() as folder:
            self.b.recap = Path(folder)
            table = Path(folder)/"rekap_pemain.csv"
            table.write_text("tim,nama,nomor\nBUL,DESPODOV,11\n",encoding="utf-8-sig")
            self.b.observe_players(self.p.form,self.tracker.teams,1.)
            self.assertEqual(self.b.known_players,{"BUL":[(11,"DESPODOV")]})
            table.write_text("tim,nama,nomor\nMUN,CAVANI,7\nMUN,RUSAK,\n",encoding="utf-8-sig")
            self.b.observe_players(self.p.form,self.tracker.teams,3.)
            self.assertIn("BUL",self.b.known_players)       # still the same match
            self.b.names = "EVE","MUN"
            self.b.observe_players(self.p.form,self.tracker.teams,5.)
            self.assertEqual(self.b.known_players,{"MUN":[(7,"CAVANI")]})
            table.unlink()

    def test_players_of_earlier_matches_tell_the_team(self):
        """EVE - MUN, 31 December 2026: with Maguire and Rashford on the plate the names still took a minute."""
        self.b.names = "EVE","MUN"
        self.b.known_players = {"MUN":[(5,"H. MAGUIRE"),(10,"M. RASHFORD"),(7,"CAVANI")],"EVE":[(9,"D. CALVERT-LEWIN")]}
        for direction,order in ((1,-1),(-1,1)):         # MUN on the left plate: the colour attacking to the right
            with self.subTest(direction):
                self.p = MatchPatterns()
                self.p.tracker.teams = "Merah","Putih"
                form = self.p.form
                for k,left in enumerate(((5,"H. MAGUIRE"),(10,"M. RASHFORD"),(7,"CAVANI"))):
                    self.b.observe_players(form,self.p.tracker.teams,500.+2*k-20*direction)
                    if k<2:                         # one or two known players are not enough
                        self.assertEqual(self.b.team_source(self.p),(None,""))
                    for i in range(20):
                        form.observe(100.+2*k+i/10,(left,(9,"D. CALVERT-LEWIN")),direction)
                self.b.observe_players(form,self.p.tracker.teams,510.-20*direction)
                self.assertEqual(self.b.team_source(self.p),(order,"Pemain"))
        self.b.sides["Putih","Merah"] = 6               # the ends say otherwise: name nobody
        self.assertEqual(self.b.team_source(self.p),(None,""))

    def test_short_view_is_not_enough_and_doubt_removes_the_name(self):
        self.assertEqual(self.watch("20:00",1,10),(None,""))
        self.assertEqual(self.watch("20:00",1,20)[0],1)
        self.assertEqual(self.watch("21:00",-1,15),(None,""))
        self.assertEqual(self.watch("22:00",1,60)[0],1)         # the longer view wins
        self.assertEqual(self.b.sides[("Merah","Putih")],self.b.MOST)

    def test_an_old_clock_is_no_evidence(self):
        self.watch("20:00",1,5)
        self.b.clock_seen = self.now-30
        for i in range(30):
            self.b.observe_sides(self.p,self.now+i)
        self.assertLess(self.b.sides[("Merah","Putih")],6)

    def test_manual_and_board_colours_come_first(self):
        self.watch("20:00",1)
        self.b.auto_mapping = {"Putih":0,"Merah":1}
        self.assertEqual(self.b.team_source(self.p),(-1,"Warna papan"))
        self.p.board_order = 1
        self.assertEqual(self.b.team_source(self.p),(1,"Manual"))

    def test_clear_colours_yield_only_to_a_full_minute(self):
        self.b.auto_mapping = {"Putih":0,"Merah":1}
        self.assertEqual(self.watch("20:00",1,50),(-1,"Warna papan"))
        self.assertEqual(self.watch("21:00",1,15),(1,"Sisi lapangan"))

    def pale(self,order):
        for _ in range(3):
            self.b.observe_kits(self.tracker.teams,order,False)

    def test_pale_colours_never_name_a_team_alone(self):
        # MAR-CZE: the white kit has red in its strip, so white seemed named first.
        self.pale(-1)
        self.assertEqual(self.b.team_source(self.p),(None,""))
        self.assertEqual(self.watch("70:00",-1,10),(None,""))
        self.assertEqual(self.watch("70:20",-1,10),(1,"Sisi lapangan"))

    def test_pale_colours_shorten_the_wait_when_the_sides_agree(self):
        self.pale(1)
        self.assertEqual(self.watch("70:00",-1,7),(1,"Sisi lapangan"))

    def test_new_match_and_new_colours_start_again(self):
        self.watch("20:00",1)
        self.tracker.teams = "Merah","Kuning"
        self.assertIsNone(self.b.team_order(self.p))
        self.tracker.teams = "Merah","Putih"
        self.b._leave(self.now)
        self.assertIsNone(self.b.team_order(self.p))

    def test_released_board_of_the_same_match_keeps_the_names(self):
        self.watch("20:00",1)
        self.b.release()
        self.assertIsNone(self.b.team_order(self.p))
        self.b.observe_board(dict(nama_1="BUL",nama_2="CRI",menit="20:10"),self.now+1)
        self.assertEqual(self.b.team_order(self.p),1)

    def test_goal_names_the_scorer_and_checks_the_sides(self):
        self.watch("20:00",-1)              # white is BUL
        self.b.score = 0,0
        goals = GoalWatch(self.b)
        self.p.shots.done.append((self.now,"b",10.))
        for i in range(2):
            self.b.observe((1,0),now=self.now+5+i)
        row = goals.poll(self.p,self.now+7)
        self.assertEqual((row["pencetak"],row["tim"]),("BUL","b"))
        self.assertEqual(self.b.sides,{("Putih","Merah"):31})

    def test_goals_alone_need_a_second_one(self):
        self.b.observe_scorer(("Merah","Putih"),1,"a")
        self.assertIsNone(self.b.team_order(self.p))
        self.b.observe_scorer(("Merah","Putih"),0,"b")
        self.assertEqual(self.b.team_order(self.p),-1)


class CheckTests(unittest.TestCase):
    def test_sign_counts_only_for_the_team_that_scored(self):
        with tempfile.TemporaryDirectory() as folder:
            def write(name,rows):
                with (Path(folder)/name).open("w",newline="",encoding="utf-8-sig") as file:
                    w = csv.DictWriter(file,rows[0].keys())
                    w.writeheader()
                    w.writerows(rows)
            row = dict(waktu="10:00:00",laga=1,pola="SERANGAN",peluang_a="TINGGI",peluang_b="RENDAH",
                       warna_a="Merah",warna_b="Putih",pemetaan_tim="Sisi lapangan")
            goal = dict(waktu="10:01:00",laga=1,tim="a",warna_a="Merah",warna_b="Putih",detik_sebelum_papan=20)
            write("analisis_1_15s.csv",[row,dict(row,waktu="09:50:00"),dict(row,pemetaan_tim="")])
            write("analisis_1_gol.csv",[goal])
            signs = by_team(folder)
            self.assertEqual(sorted(signs),[("RENDAH",False)]*2+[("TINGGI",False),("TINGGI",True)])
            self.assertIn("50% (1 dari 2 tanda)",team_report(signs))
            write("analisis_1_gol.csv",[dict(goal,tim="")])
            self.assertEqual(len(by_team(folder)),2)


if __name__ == "__main__":
    unittest.main()
