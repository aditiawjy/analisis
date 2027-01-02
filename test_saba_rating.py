import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from defense_windows import DefenseWindows
from player_form import PlayerForm
from saba_rating import BlockTracker, Ratings, alerts, history, leaders


class RatingTests(unittest.TestCase):
    def block(self,x=92,extra=(),side=1):
        f = PlayerForm()
        f.saba_active = True
        f.votes = [[40,0],[0,40]]
        i = f.index((4,"SILVA"),1)
        f.players[i]["sentuhan"] = 20
        f.changes.append((0,1,i))
        tracker = BlockTracker()
        for t,dx in [(0,-5),(.25,0),(.5,-3)]:
            tracker.observe(t,(x+side*dx,34),[(1,x,34),*extra],side)
        tracker.resolve(1.2,f,[(0,"a",14)])
        return f,i

    def test_block_and_correction(self):
        f,i = self.block()
        f.stops[.25,"b"] = i
        f.losses[.3,"a"] = (None,i)
        self.assertEqual(f.roster({(0,"a"):"mental"})[0]["mark"],6.3)
        self.assertEqual(f.roster({(0,"a"):"ditepis"})[0]["did"]["blok"],0)
        f.saba_active = False
        self.assertEqual(f.roster({(0,"a"):"mental"})[0]["did"]["blok"],0)

    def test_goal_line_and_resume(self):
        f,_ = self.block(.6,side=-1)
        restored = PlayerForm()
        restored.load(f.dump(),lambda t:t,lambda k:k)
        self.assertFalse(restored.saba_active)
        restored.saba_active = True
        self.assertEqual(restored.roster({(0,"a"):"mental"})[0]["mark"],6.6)

    def test_crowd(self):
        self.assertFalse(self.block(extra=[(0,92,34)])[0].blocks)

    def test_live_and_history(self):
        f,_ = self.block()
        rows = f.roster({(0,"a"):"mental"})
        names = dict(a="AAA",b="BBB")
        track = Ratings()
        self.assertIn("blok tembakan",track.update(rows,names))
        self.assertIn("SILVA",leaders(rows,names))
        with tempfile.TemporaryDirectory() as folder:
            track.save(folder,"01",rows,names)
            rows[0]["mark"] = 7.3
            track.save(folder,"02",rows,names)
            self.assertIn("+1.0",history(folder))
            self.assertEqual(len(list(Path(folder).rglob("*.json"))),2)

    def test_pressure_only_with_evidence(self):
        w = DefenseWindows()
        p = SimpleNamespace(exposures=w)
        w.samples.extend([(1,0),(2,0)])
        w.breaches.extend([(1,0,1,"bebas"),(2,0,2,"tembus")])
        args = p,5,dict(a="AAA",b="BBB"),{"ditembus_dari_a":"kanan"},[("",[]),("",[])]
        self.assertFalse(alerts(*args))
        w.evidence.extend([(t,0,1,phase) for phase in (1,2) for t in (1,2)])
        self.assertIn("kanan",alerts(*args))
