import unittest
from collections import deque
from types import SimpleNamespace as NS

import numpy as np

from match_patterns import MatchPatterns
from pitch_mapper import Projection, along
from player_tracker import Marker, Movement, PlayerTracker, RUN_SPEED, Strides, summarize_tracks, visible_motion


VIEW = Projection(320,180,-.3,16.,52.5,34)


def image(u,v):
    """Image point of a spot on the pitch."""
    y = VIEW.row(v)
    return VIEW.column(u,y),y


def run(speeds,rate=.15,frames=8,noise=0.,view=VIEW,rows=None):
    """Follow players with the given metres per second; one speed per player at the end."""
    strides,rng = Strides(),np.random.default_rng(3)
    rows = rows or [15+8*i for i in range(len(speeds))]
    place = lambda n:[image(40+s*n*rate,v) for s,v in zip(speeds,rows)]
    seen = [[(x+rng.normal(0,noise),y) for x,y in place(n)] for n in range(frames)]
    for n in range(1,frames):
        found = strides.follow({i:(*b,*a) for i,(a,b) in enumerate(zip(seen[n-1],seen[n]))},view,(n-1)*rate,n*rate)
    return [found.get(i) for i in range(len(speeds))]


class StrideTests(unittest.TestCase):
    def test_metres_do_not_depend_on_the_side_of_the_pitch(self):
        far,near = run([4.,4.],rows=[8,60])
        self.assertAlmostEqual(far,4.,delta=.1)
        self.assertAlmostEqual(near,4.,delta=.1)
        # The same run covers far fewer pixels at the far side.
        width = lambda v:image(44,v)[0]-image(40,v)[0]
        self.assertLess(width(8),.8*width(60))

    def test_without_a_map_the_row_gives_the_scale(self):
        for v in (8,34,60):
            self.assertAlmostEqual(run([4.],rows=[v],view=None)[0],4.,delta=1.4)
        self.assertGreater(along(None,(100,200),(120,200)),0)

    def test_jitter_of_a_box_is_not_a_run(self):
        still = run([0.]*12,noise=2.5,rows=list(range(6,66,5)))
        self.assertLessEqual(sum(abs(v)>RUN_SPEED for v in still),1)

    def test_a_speed_needs_some_time(self):
        self.assertEqual(run([5.],frames=2),[None])
        self.assertIsNotNone(run([5.],frames=3)[0])

    def test_new_number_same_player(self):
        s = Strides()
        spot = lambda n:image(40+5*n*.15,30)
        for n in (1,2,3):
            s.follow({7:(*spot(n),*spot(n-1))},VIEW,(n-1)*.15,n*.15)
        moves = {9:(*spot(4),*spot(3))}
        self.assertAlmostEqual(s.follow(moves,VIEW,3*.15,.6,{9:7})[9],5.,delta=.1)
        self.assertIsNone(Strides().follow(moves,VIEW,3*.15,.6,{9:7})[9])

    def test_impossible_step_and_a_gap_start_anew(self):
        s = Strides()
        s.paths = {7:deque([(0.,0.),(.3,2.)])}
        self.assertNotIn(7,s.follow({7:(*image(48,30),*image(40,30))},VIEW,.3,.45))
        self.assertIsNone(s.follow({7:(*image(41,30),*image(40,30))},VIEW,.45,.6)[7])
        s.paths = {7:deque([(0.,0.),(.3,2.)])}
        self.assertIsNone(s.follow({7:(*image(41,30),*image(40,30))},VIEW,2.,2.15)[7])


class MovementTests(unittest.TestCase):
    def test_unknown_speed_is_seen_but_runs_nowhere(self):
        tracks = [[(100,100,3.),(110,150,0.),(150,100,None)],[(120,130,-3.),(125,160,0.),(160,130,None)]]
        m = summarize_tracks(tracks,[[(0,0)]*3]*2,1)
        self.assertEqual((m.forward,m.back,m.matches,m.valid),((1,1),(0,0),6,True))

    def test_right_after_a_cut_nothing_is_known(self):
        blank = [[(100+9*i,100,None) for i in range(5)] for _ in "ab"]
        self.assertFalse(summarize_tracks(blank,[[(0,0)]*5]*2,1).valid)
        blank[0] = [(x,y,0.) for x,y,_ in blank[0]]
        self.assertFalse(summarize_tracks(blank,[[(0,0)]*5]*2,1).valid)     # one team only

    def tracker(self):
        """Team a runs right, team b walks back; the camera pans along. Half-way the numbers change."""
        t = PlayerTracker()
        t.teams = ("Merah","Putih")
        t.shared_kit = NS(separate=lambda points,*_:points)
        t.orientation = NS(manual=True,history=deque(),observe=lambda now,keeper,points,teams,current:current)
        t.body = NS(generation=0,shift=(-9.,0.),keeper=None,officials=None,other_kits={},pale=(0,0),ids={},sizes={},
                    pitch=NS(view=None,outline=None))
        for n in range(7):
            points = [(team,x-9*n,y) for team,start,speed,rows in (("Merah",40,4.,(15,30,45)),("Putih",60,1.,(20,35,50)))
                      for x,y in (image(start+speed*n*.15,v) for v in rows)]
            t.body.ids = {(x,y):i+(20 if n>=5 else 0) for i,(_,x,y) in enumerate(points)}
            t.body.pitch.view = Projection(320-9*n,180,-.3,16.,52.5,34)
            t.body.detect = lambda *_,points=points:points
            m = t.observe(np.zeros((360,640,3),np.uint8),n*.15)
        return t,m

    def test_the_whole_path_through_the_tracker(self):
        t,m = self.tracker()
        self.assertEqual((m.forward,m.back),((3,0),(0,0)))
        self.assertAlmostEqual(np.mean([v for *_,v in t.tracks[0]]),4.,delta=.4)
        self.assertGreater(min(t.screen_speeds[:3]),30)         # the tempo keeps its pixels

    def test_no_old_tempo_while_a_team_is_out_of_sight(self):
        t,_ = self.tracker()
        t.body.detect = lambda *_:[("Merah",100+30*i,120) for i in range(5)]
        self.assertIsNone(t.observe(np.zeros((360,640,3),np.uint8),1.05))
        self.assertEqual((t.tracks,t.screen_speeds),((),[]))
        t,_ = self.tracker()
        t.clear_motion()
        self.assertEqual(t.screen_speeds,[])

    def test_arrow_only_for_a_known_speed(self):
        p = MatchPatterns()
        p.last,p.current = 1.,Movement((2,2),(1,1),(0,0),(0,0),40,4,True)
        teams = [[Marker(50,100,1.,3.),Marker(70,100,1.,None)],[Marker(90,100,1.,1.),Marker(95,130,1.,-2.5)]]
        _,arrows = visible_motion(teams,p,1.)
        self.assertEqual(sorted(arrows.values()),[-1,0,1])


if __name__ == "__main__":
    unittest.main()
