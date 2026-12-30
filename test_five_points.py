import unittest

from five_points import Midfield, five_points, points_text
from situasi import openness_text
from test_exchange import REAL, match
from weak_spots import BEHIND, OUTRUN, SPACE


def cross(field,start,team=0,way=1,touch=None,near=9.,seconds=3.,marked=True,end=70.):
    """The ball goes from 35 to `end` metres of the team, with an opponent `near` metres beside it."""
    n = round(seconds*10)
    for i in range(n+1):
        depth = 35+(end-35)*i/n
        x = depth if (way==1)==(team==0) else 105-depth
        men = [(team,x,34.)]+([(1-team,x,34.+near)] if marked else [])
        field.observe(start+i/10,team if touch is None else touch,(x,34.),men,[(x,34.),(x,34.+near)],way)


def full(**new):
    """A minute in which the ball was always in sight and nothing happened."""
    p = match(new.pop("attacks",[]),moving=1.,**new)
    p.midfield.seen.extend(i/5 for i in range(301))
    return p


class MidfieldTests(unittest.TestCase):
    def test_both_teams_and_directions(self):
        for way in (1,-1):
            field = Midfield()
            cross(field,0,0,way)
            cross(field,10,1,way)
            self.assertEqual([team for _,team in field.done],[0,1])

    def test_what_does_not_count(self):
        for name,new in dict(tertekan=dict(near=2.),kaus_tak_dikenal=dict(near=2.,marked=False),pelan=dict(seconds=12.),
                             operan_mundur_lawan=dict(touch=1),belum_lewat=dict(end=60.),arah_belum_pasti=dict(way=None)).items():
            with self.subTest(name):
                field = Midfield()
                cross(field,0,**new)
                self.assertEqual(field.done,[])

    def test_a_replay_in_between_breaks_it_off(self):
        field = Midfield()
        cross(field,0,end=60.)
        field.observe(3.1,None,None,[],[],1,True)
        for i in range(5):
            field.observe(3.2+i/10,0,(62.+2*i,34.),[(0,62.+2*i,34.)],[],1)
        self.assertEqual(field.done,[])


class FivePointsTests(unittest.TestCase):
    def test_quiet_minute_is_closed(self):
        r = full().openness()
        self.assertEqual((r["poin"],r["poin_terjawab"],r["poin_arti"]),(0,5,"Tertutup"))
        self.assertIn("POIN 0/5  ·  TERTUTUP  ·  ✗ bergantian",points_text(r))

    def test_every_question_gives_a_point(self):
        p = full(attacks=REAL)
        steps = [(lambda:None,"Tertutup"),
                 (lambda:p.midfield.done.extend([(10.,0),(30.,1)]),"Cenderung tertutup"),
                 (lambda:p.support.done.extend([(12.,0,3),(33.,1,5)]),"Sedang"),
                 (lambda:p.weak.fired.extend([(15.,BEHIND,0),(40.,OUTRUN,1)]),"Terbuka")]
        for points,(step,word) in enumerate(steps,1):
            step()
            p._live.clear()
            r = p.openness()
            self.assertEqual((r["poin"],r["poin_arti"]),(points,word))
        for t,key in ((14.,"a"),(34.,"b"),(50.,"a")):
            p.entries.events.append((t,key))
        p.entries.origin = lambda t,key,end=None:"serangan"
        p._live.clear()
        r = p.openness()
        self.assertEqual((r["poin"],r["poin_arti"]),(5,"Sangat terbuka"))

    def test_the_score_of_0_to_100_stays_the_same(self):
        p = full(attacks=REAL)
        before = p.openness()
        p.midfield.done.extend([(10.,0),(30.,1)])
        p._live.clear()
        after = p.openness()
        self.assertNotEqual(before["poin"],after["poin"])
        self.assertEqual((before["skor_keterbukaan"],openness_text(before)),(after["skor_keterbukaan"],openness_text(after)))

    def test_once_is_not_often(self):
        p = full()
        p.midfield.done.append((10.,0))
        p.support.done += [(12.,0,5),(33.,1,2)]
        p.weak.fired += [(15.,OUTRUN,0),(17.,BEHIND,0),(30.,SPACE,0)]      # one chase, and one of another kind
        self.assertEqual(p.openness()["poin"],0)

    def test_no_is_not_said_when_the_ball_was_hardly_seen(self):
        p = match(REAL,moving=1.)
        r = p.openness()
        self.assertEqual((r["poin"],r["poin_terjawab"],r["poin_arti"]),(1,1,""))
        self.assertIn("POIN 1/5  ·  4 belum terbaca  ·  ✓ bergantian  ? tengah",points_text(r))
        p.tracker.orientation.manual = p.tracker.orientation.confirmed = False
        p._live.clear()
        self.assertEqual(points_text(p.openness()),"")

    def test_one_side_pressing_has_its_own_name(self):
        p = full(attacks=[(5.,8.,"b"),(20.,24.,"b"),(35.,38.,"b"),(50.,54.,"b")])
        p.midfield.done += [(4.,1),(30.,1)]
        p.support.done += [(12.,1,4),(33.,1,5)]
        r = p.openness()
        self.assertEqual((r["poin"],r["poin_arti"]),(2,"Tekanan satu arah · Putih"))
        self.assertIn("TEKANAN SATU ARAH ENG",points_text(r,{"Putih":"ENG"}))

    def test_only_for_a_whole_minute(self):
        self.assertEqual(points_text(full().openness(30)),"")


if __name__=="__main__":
    unittest.main()
