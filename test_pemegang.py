import unittest

from match_patterns import MatchPatterns
from possession_tracker import BallHolder, PossessionTracker, Sample


class HolderTests(unittest.TestCase):
    def setUp(self):
        self.h = BallHolder()

    def test_short_gap_between_touches_of_one_team(self):
        self.h.observe(10,0,30.)
        self.h.observe(11.5,0,45.)
        self.assertEqual(self.h.during([9,10,10.5,11.5,11.6],20),[None,None,(0,35.),(0,45.),None])

    def test_long_gap_and_other_team(self):
        for t,team in ((10,0),(11.6,0),(12.,1),(12.5,1)):
            self.h.observe(t,team,50.)
        self.assertEqual(self.h.during([11,11.8,12.2],20),[None,None,(1,50.)])

    def test_duel_or_pause_in_between(self):
        self.h.observe(10,0,50.)
        self.h.observe(10.5,None,stop=True)
        self.h.observe(11,0,50.)
        self.assertEqual(self.h.during([10.3,10.8],20),[None,None])

    def test_later_touches_are_not_known_yet(self):
        self.h.observe(10,0,50.)
        self.h.observe(11,0,50.)
        self.assertEqual(self.h.during([10.5],10.8),[None])

    def test_unknown_position(self):
        self.h.observe(10,1)
        self.h.observe(11,1,60.)
        self.h.observe(12,1)
        self.h.observe(13,1)
        self.assertEqual(self.h.during([10.5,11.5,12.5],20),[(1,60.),(1,60.),(1,None)])


class HeldTests(unittest.TestCase):
    def test_seconds_on_the_ball_in_the_last_quarter_minute(self):
        p = PossessionTracker()
        for t,owner in ((80,1),(90,0),(91,0),(92,-1),(93,1),(101,0)):
            p.history.append(Sample(t,.25,seen=True,owner=owner))
        self.assertEqual(p.held_by(100),{"pegang_bola_a":.5,"pegang_bola_b":.2})


class EstimateTests(unittest.TestCase):
    def likely(self,*samples):
        p = PossessionTracker()
        for t,values in samples:
            p.record(Sample(t,.25,**values))
        return [s.likely for s in p.history],[s.owner for s in p.history]

    def test_hidden_ball_stays_with_the_last_team_for_a_second(self):
        touch = dict(seen=True,pending_team=1)
        found,owners = self.likely((10,touch),(10.5,{}),(11,{}),(11.25,{}),(11.5,{}))
        self.assertEqual(found,[1,1,1,-1,-1])
        self.assertEqual(owners,[-1]*5)             # an estimate is never counted

    def test_loose_ball_duel_or_pause_ends_it(self):
        touch = dict(seen=True,owner=0)
        for reason in ("Bola bebas","Diperebutkan"):
            self.assertEqual(self.likely((10,touch),(10.25,dict(seen=True,reason=reason)),(10.5,{}))[0],[0,-1,-1])
        p = PossessionTracker()
        p.record(Sample(10,.25,seen=True,owner=0))
        p.record(Sample(10.5,0.))
        self.assertEqual(p.history[-1].likely,-1)


class ReportTests(unittest.TestCase):
    def report(self,touches,direction=1,reason=""):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.direction = direction
        for i in range(91):
            t = 100+i/6
            p.quality.append((t,True,True,False,""))
            p.possession.history.append(Sample(t,1/6))
        for t,team,x in touches:
            p.holder.observe(t,team,x)
        return p.report_15(115)

    def test_hidden_ball_counts_for_the_same_team(self):
        r = self.report([(100+i,0,20.) for i in range(16)])
        self.assertEqual((r["kontrol_pct"],r["kontrol_terlihat_pct"]),(100,0))
        self.assertIn("Merah",r["kesimpulan"])
        self.assertNotEqual(r["keyakinan"],"TINGGI")        # nothing was really seen

    def test_side_follows_the_direction(self):
        r = self.report([(100+i,1,20.) for i in range(16)],-1)
        self.assertIn("Putih",r["kesimpulan"])

    def test_sparse_touches_prove_nothing(self):
        r = self.report([(100+2*i,0,20.) for i in range(8)])
        self.assertEqual(r["kontrol_pct"],0)


if __name__ == "__main__":
    unittest.main()
