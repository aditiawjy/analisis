import unittest

from defense_tracker import AttackTracker, attack_text
from match_patterns import MatchPatterns
from possession_tracker import Sample
from ringkasan import shots_seen
from shot_tracker import ShotTracker


class ShotTests(unittest.TestCase):
    def setUp(self):
        self.s = ShotTracker()

    def feed(self,points,t=10.,step=1/6,touch=None,direction=1,broken=()):
        for i,p in enumerate(points):
            self.s.observe(t+i*step,p,touch,direction,broken=i in broken)
        return t+len(points)*step

    def shots(self):
        return [(k,round(d)) for _,k,d in self.s.done]

    def test_fast_ball_at_either_goal(self):
        self.feed([(92.6,38.8),(96.2,35.),(100.,31.)])
        self.assertEqual(self.shots(),[("a",13)])
        self.feed([(12.6,35.8),(9.8,32.1),(7.1,28.7),(4.5,25.6)],30)
        self.assertEqual(self.shots(),[("a",13),("b",13)])

    def test_passes_dribbles_and_wide_balls_are_not_shots(self):
        self.feed([(77.3,22.7),(79.8,21.8),(82.4,20.7),(85,19.7),(90.2,17)])       # a pass, 16 m/s
        self.feed([(86.4,42.6),(88,37.7),(88.5,33),(89,28)],20)                     # across the box
        self.feed([(80,5),(84,5.5),(88,6),(92,6.5),(96,7)],30)                      # down the wing
        self.feed([(88,34),(94,34)],40)                                             # one jump only
        self.feed([(70,34),(82,34),(94,34),(103,34)],50)                            # impossible speed
        self.assertEqual(self.shots(),[])

    def test_ball_in_the_goal_after_it_was_hidden(self):
        end = self.feed([(87,25.6),(89.9,24.4)])
        self.feed([(104.7,27.7),None,(104.9,33.4),(104.2,27.5)],end+2,broken=(0,))
        self.assertEqual(self.shots(),[("a",18)])

    def test_ball_behind_the_line_beside_the_goal(self):
        end = self.feed([(87,25.6),(89.9,24.4)])
        self.feed([(104.7,10),(104.7,10),(104.7,10)],end+1)
        self.assertEqual(self.shots(),[])

    def test_jump_after_losing_the_ball_has_no_speed(self):
        self.feed([(90,34),(94,34),(98,34)],broken=(1,2))
        self.assertEqual(self.shots(),[])

    def test_back_pass_to_the_own_keeper(self):
        self.feed([(80,34)]*4,touch=1)
        self.feed([(88,34),(92,34),(96,34),(100,34)],11)
        self.assertEqual(self.shots(),[])

    def test_counted_once_and_not_across_a_break(self):
        self.feed([(88,34),(92,34),(96,34),(100,34),(104,34),(104.5,34),(104.5,34)])
        self.assertEqual(self.shots(),[("a",17)])
        self.feed([(88,34),(92,34)],30)
        self.s.observe(30.3,None,None,1,True)
        self.feed([(96,34)],30.4)
        self.assertEqual(len(self.s.done),1)

    def test_waits_for_the_direction(self):
        self.feed([(92.6,38.8),(96.2,35.),(100.,31.)],direction=None)
        self.assertEqual(self.shots(),[])
        self.s.observe(60,None,None,-1)
        self.assertEqual(self.shots(),[("b",13)])

    def test_team_is_named_only_after_the_direction_settled(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        mode = p.tracker.orientation
        mode.manual,mode.confirmed = False,True
        p.shots.waiting = [(5,1,12.,None)]
        p.possession.history.append(Sample(6,.2))
        p.follow_shots(None,6,False)
        self.assertEqual(p.shots.done,[])
        mode.settled = True
        p.follow_shots(None,7,False)
        self.assertEqual(p.shots.done,[(5,"a",12.)])

    def test_stats_and_texts(self):
        self.s.done = [(10,"a",12.),(70,"a",25.),(75,"b",10.)]
        stats = self.s.stats(80)
        self.assertEqual([stats[f"tembakan_a_{w}"] for w in ("30s","60s","laga")],[1,1,2])
        self.assertEqual((stats["tembakan_dekat_a_laga"],stats["tembakan_dekat_a_60s"]),(1,0))
        text = attack_text({**AttackTracker().stats(80),**stats},("Putih","Biru"))
        self.assertIn("Putih belum ada serangan  ·  2 tembakan",text)
        self.assertNotIn("tembakan",attack_text(AttackTracker().stats(80),("Putih","Biru")))

    def test_summary_adds_up_after_a_restart(self):
        rows = [dict(tembakan_a_laga=str(n),tembakan_dekat_a_laga=str(min(n,1))) for n in (0,2,3,0,1)]
        self.assertEqual(shots_seen(rows,"a"),[4,2])
        self.assertIsNone(shots_seen([{}],"a"))

    def test_report_names_the_shot(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        for i in range(91):
            p.quality.append((100+i/6,True,True,False,""))
        p.shots.done = [(110,"b",14.)]
        report = p.report_15(115)
        self.assertEqual((report["kesimpulan"],report["keyakinan"]),
                         ("Putih menyerang, belum masuk kotak, 1 tembakan.","SEDANG"))


if __name__ == "__main__":
    unittest.main()
