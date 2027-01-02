import json
import unittest

from dribbles import Dribbles
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from player_form import WORTH, deeds_text
import test_duels


def run(men,speed=6.,seconds=3.,start=60.,runner=True,touch=True):
    """Team 0 runs at x=105 along the middle; men of team 1 stand still at (x, y)."""
    d = Dribbles()
    for i in range(int(seconds*10)+1):
        x = start+speed*i/10
        own = [(0,x-.5 if runner else start,34.)]
        d.observe(i/10,0 if touch and i%2==0 else None,(x,34.),own+[(1,*m) for m in men],1)
    d.finish()
    return d


class DribbleTests(unittest.TestCase):
    def test_every_man_he_passes_counts(self):
        self.assertEqual([r[2:] for r in run([(66,35)]).done],[(0,1)])
        (began,t,team,many),= run([(64,35),(68,33),(73,34.5)]).done
        self.assertEqual((began,team,many),(0.,0,3))
        self.assertTrue(2<t<3)

    def test_who_was_not_in_the_way(self):
        self.assertEqual(run([(66,38.)]).done,[])       # beside his way
        self.assertEqual(run([(58,34.)]).done,[])       # behind him from the start
        self.assertEqual(run([(90,34.)]).done,[])       # still in front at the end

    def test_a_ball_that_passes_without_him_is_a_pass_or_a_shot(self):
        self.assertEqual(run([(66,35)],runner=False).done,[])       # ARMSTRONG shot past ALVAREZ
        self.assertEqual(run([(66,35)],touch=False).done,[])

    def test_nothing_is_joined_across_a_pause(self):
        d = Dribbles()
        for i in range(31):
            x = 60+.6*i
            d.observe(i/10,0,(x,34.),[(0,x-.5,34.),(1,66.,35.)],1,stop=i==12)
        d.finish()
        self.assertEqual(d.done,[])
        d.observe(4.,0,(60.,34.),[(0,60.,34.)],None)
        self.assertIsNone(d.owner)


class RunnerTests(unittest.TestCase):
    """The same match as in test_duels, where GALLARDO of team 1 is on the plate."""
    setUp = test_duels.NameTests.setUp

    def row(self,p):
        return next(r for r in p.form.roster({}) if r["name"]=="GALLARDO")

    def test_he_gets_it_for_each_man_and_more_for_several(self):
        self.p.dribbles.fresh.append((3.,4.,1,3))
        self.p.tell_form(6.)
        row = self.row(self.p)
        self.assertEqual((row["did"]["lewat"],row["did"]["solo"]),(3,1))
        self.assertAlmostEqual(3*WORTH["lewat"]+WORTH["solo"],.8)
        self.assertEqual(row["mark"],6.8)
        self.assertEqual(self.p.players_stats()["pemain_melewati_b"],"GALLARDO (23) 3")
        self.assertIn("JAGO LEWATI LAWAN:  MEX GALLARDO 3x",deeds_text(self.p.form.actions({}),{"a":"ITA","b":"MEX"}))
        again = MatchPatterns()
        restore(again,json.loads(json.dumps(snapshot(self.p))),100.)
        self.assertEqual([(run,n) for run,(_,n) in again.form.runs.items()],[((104.,"b"),3)])

    def test_two_names_are_a_pass(self):
        form = self.p.form
        who = form.holder(4.,form.squad("b"))
        other = next(i for i,q in enumerate(form.players) if i!=who)
        form.changes.append((3.6,form.squad("b"),other))
        form.changes.append((3.8,form.squad("b"),who))
        self.assertTrue(form.ran_past(3.,4.,1,2))
        self.assertEqual(form.runs,{})


if __name__=="__main__":
    unittest.main()
