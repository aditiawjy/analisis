import unittest
from types import SimpleNamespace as NS

from match_patterns import MatchPatterns
from monitor_video import LiveCadence


class SabaCaptureTests(unittest.TestCase):
    def setUp(self):
        self.p = MatchPatterns()
        self.p.reset(("Merah","Putih"))
        self.p.form.saba_active = True
        self.p.tracker.body = NS(ball=NS(measured=True,discontinuity=False))

    def sample(self,x,y=34,t=1):
        self.p.last = t
        self.p.possession.history.append(NS(seen=True,absolute=x,lateral=y))
        return self.p.live_interval(t)

    def test_zones_on_both_sides(self):
        for x in (10,95):
            self.assertEqual(self.sample(x),1/25)
            self.assertEqual(self.sample(x,8),1/15)
            self.assertEqual(self.sample(x,1),.1)
        for x in (21,84):
            self.assertEqual(self.sample(x),1/15)
        self.assertEqual(self.sample(50),.1)

    def test_loss_pause_and_shot(self):
        p = self.p
        self.sample(12)
        p.tracker.body.ball.measured = False
        self.assertEqual(self.sample(50,t=1.3),.04)
        self.assertEqual(p.live_interval(1.6),.1)
        p.shots.done.append((2,"a",24))
        self.assertEqual(p.live_interval(4.99),.04)
        self.assertEqual(p.live_interval(5),.1)
        p.paused = "Transisi kamera"
        self.assertEqual(p.live_interval(3),.1)
        p.paused = ""
        p.form.saba_active = False
        self.assertEqual(self.sample(12,t=3),.1)

    def test_scheduler_switches_without_backlog(self):
        cadence = LiveCadence()
        self.assertEqual(cadence.delay(0,.01),90)
        self.assertEqual(cadence.delay(.1,.11,1/15),57)
        self.assertEqual(cadence.delay(.167,.177,.04),30)
        self.assertEqual(cadence.delay(.207,.307,.04),1)
        self.assertEqual(cadence.delay(.308,.318),90)

    def test_fast_block_rating_and_correction(self):
        p = self.p
        f = p.form
        f.votes = [[40,0],[0,40]]
        i = f.index((4,"SILVA"),1)
        f.players[i]["sentuhan"] = 20
        f.changes.append((0,1,i))
        p.shots.done.append((.9,"a",16))
        p.tracker.body.pitch = NS(view=NS(ground=lambda x,y:(x,y)))
        p.tracker.feet = lambda:[(1,92,34)]
        p.tracker.direction = 1
        for j,x in enumerate((91.2,92,91.5)):
            t = 1+j/25
            self.assertEqual(self.sample(x,t=t),.04)
            p.follow_mistakes(None,t,False)
        p.unnamed.append([0,1.04])
        p.follow_mistakes(None,1.8,True)
        self.assertFalse(f.blocks)
        p.unnamed.clear()
        p.follow_mistakes(None,2,True)
        self.assertEqual(f.roster({(.9,"a"):"mental"})[0]["mark"],6.3)
        self.assertEqual(f.roster({(.9,"a"):"ditepis"})[0]["did"]["blok"],0)
