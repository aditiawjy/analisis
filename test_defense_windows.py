import unittest
from defense_windows import DefenseWindows


class DefenseTests(unittest.TestCase):
    def attack(self,owner):
        model = DefenseWindows()
        for t,d,b in [(0,52,49),(1.5,41,40),(3,30,29),(4,19,24),(4.2,18,23),(4.4,17,22)]:
            x = lambda depth: depth if owner else 105-depth
            players = [(owner,x(d),34,1),(owner,x(10),34,2),
                       (1-owner,x(b),35,3),(1-owner,x(32),44,4),(1-owner,x(5),34,5)]
            model.observe(t,(x(d),34),players,[(a,y) for _,a,y,_ in players],1,owner)
        return model

    def test_direction_and_expiry(self):
        for owner in (0,1):
            m = self.attack(owner)
            self.assertEqual(m.counts(5,30,1-owner),(1,1,1,1,1))
            self.assertIsNone(m.counts(5,60,owner))
            self.assertIsNone(m.counts(35,30,1-owner))
            self.assertEqual(m.counts(35,60,1-owner),(1,1,1,1,1))
            self.assertIsNone(m.counts(65,60,1-owner))
            self.assertEqual(len(m.stats(5)),20)

    def test_separate_attacks_and_windows(self):
        m = self.attack(0)
        self.assertEqual(m.verdict(5,60,1),"Ada celah")
        self.assertEqual(m.verdict(5,60,0),"Data kurang")
        for t in (40,40.2):
            m.observe(t,(88,34),[(0,88,34,1),(1,95,34,2),(1,93,40,3)],[],1,0)
        self.assertEqual(m.verdict(41,60,1),"MUDAH DITEMBUS (2x)")
        self.assertEqual(m.verdict(41,30,1),"Ada celah")
        self.assertEqual(m.verdict(101,60,1),"Data kurang")

    def test_unconfirmed_both_directions_and_confidence(self):
        for attacker in (0,1):
            for direction in (-1,1):
                side = 1-attacker
                m = DefenseWindows()
                x = 90 if direction==1-2*attacker else 15
                players = [(attacker,x,34,2),(side,x,40,3),(side,x,44,4)]
                for t in (1,1.15,40,40.15):
                    m.observe(t,(x,34),players,[],direction,-1,crossed={side})
                self.assertEqual(m.verdict(41,60,side),"MUDAH DITEMBUS (2x)")
                self.assertEqual(m.confidence(41,60,side),"sedang")
                self.assertEqual(m.verdict(41,30,side),"Ada celah")
                self.assertEqual(m.confidence(41,30,attacker),"-")
                self.assertEqual(m.verdict(101,60,side),"Data kurang")

    def test_attack_entry_with_runner_but_no_shooting_room(self):
        m = DefenseWindows()
        players = [(0,94,47,1),(1,94,49,2),(1,92,41,3)]
        for t in (1,1.1):
            m.observe(t,(94,47),players,[],1,-1,entered=0)
        self.assertEqual(m.verdict(2,30,1),"Ada celah")
        self.assertEqual(m.counts(2,30,1),(0,)*5)

    def test_reject_own_build_up_contested_and_bad_tracking(self):
        m = DefenseWindows()
        players = [(0,90,34,2),(1,90,41,3),(1,90,44,4)]
        for t in (1,1.1):
            m.observe(t,(90,34),players,[],1,-1,touch=1)
            m.observe(t,(90,34),players,[],1,-1,reliable=False)
            m.observe(t,(90,34),players+[(1,90,34.5,5)],[],1,-1)
            m.observe(t,(90,34),players,[],1,1)
            m.observe(t+.01,(90,34),players,[],1,-1)
        self.assertFalse(m.events)
        self.assertFalse(m.samples)

    def test_confidence_requires_direct_control_for_high(self):
        m = DefenseWindows()
        players = [(0,90,34,2),(1,90,41,3),(1,90,44,4)]
        for t in (1,1.1):
            m.observe(t,(90,34),players,[],1,-1)
        self.assertEqual(m.confidence(2,30,1),"rendah")
        for i in range(10):
            m.observe(2+i/10,(90,34),players,[],1,0)
        self.assertEqual(m.confidence(4,30,1),"tinggi")
        self.assertEqual(m.verdict(4,30,1),"Ada celah")

    def test_live_pipeline_keeps_possession_unknown(self):
        from match_patterns import MatchPatterns
        from types import SimpleNamespace as NS
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.orientation.manual = True
        p.tracker.direction = 1
        p.tracker.body = NS(pitch=NS(view=NS(ground=lambda x,y:(x,y))),people=[])
        p.tracker.feet = lambda: [(0,90,34),(1,90,41),(1,91,44)]
        p.defense.crossings.append((1,1))
        for t in (1,1.15):
            s = NS(time=t,seen=True,absolute=90,lateral=34,confidence=.85,owner=-1)
            p.possession.history.append(s)
            p.follow_mistakes(None,t,False)
            self.assertEqual(s.owner,-1)
        self.assertEqual(p.exposures.verdict(2,30,1),"Ada celah")
        self.assertEqual(p.exposures.confidence(2,30,1),"sedang")
        self.assertEqual(p.exposures.verdict(2,30,0),"Data kurang")

    def test_unknown_stop_and_flank(self):
        m = DefenseWindows()
        players = [(0,88,10,1),(1,94,34,2),(1,90,44,3)]
        for t in range(5):
            m.observe(t,(88,10),players,[],1,0)
            m.observe(t+.1,(88,34),players,[],1,-1)
        self.assertEqual(m.counts(5,30,1),(0,)*5)
        m.observe(6,None,[],[],1,-1,True)
        self.assertIsNone(m.side)
