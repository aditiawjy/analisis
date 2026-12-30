import unittest
from types import SimpleNamespace as NS

from chance_tracker import ChanceTracker, GoalWatch, chance_text
from goal_pattern import GoalStory
from weak_spots import WeakSpots
from shot_result import ShotResults
from shot_tracker import ShotTracker


class DangerTests(unittest.TestCase):
    def setUp(self):
        self.s = ShotTracker()

    def carry(self,team=0,direction=1,t=10.,side=1):
        """The ball carried slowly to 10 metres from the goal."""
        for i,x in enumerate((90.,91.5,93.,94.5,96.)):
            self.s.observe(t+i/6,(x if side==1 else 105-x,36.),team,direction)
        return t+4/6

    def shots(self):
        return [(k,round(d)) for _,k,d in self.s.done]

    def hide(self,start,end,direction=1):
        while start+1/6<end:
            start += 1/6
            self.s.observe(start,None,None,direction)

    def test_ball_lost_at_the_kick_and_back_at_the_goal_line(self):
        for team,side in ((0,1),(1,-1)):
            with self.subTest(team=team):
                self.setUp()
                end = self.carry(team,side=side)
                self.hide(end,end+1.8)
                self.s.observe(end+1.8,(102.6 if side==1 else 2.4,18.3),None,1)
                self.assertEqual(self.shots(),[("ab"[team],9)])
                self.assertEqual(self.s.done[0][0],end)
                stats = self.s.stats(end+2)
                self.assertEqual((stats[f"tembakan_dugaan_{'ab'[team]}_30s"],stats[f"bahaya_{'ab'[team]}_30s"]),(1,1))

    def test_long_shot_next_seen_at_the_keeper(self):
        for team,side in ((0,1),(1,-1)):
            with self.subTest(team=team):
                self.setUp()
                at = lambda x:x if side==1 else 105-x
                self.s.observe(10,(at(77),32.),team,1)
                self.hide(10,11.8)
                self.s.observe(11.8,(at(104),37.),None,1)
                self.assertEqual(self.shots(),[("ab"[team],28)])

    def test_passes_into_the_box_are_not_long_shots(self):
        for start,end,dt,touch in (((77,32.),(97,36.),2.,None),     # too slow
                                   ((77,32.),(99,36.),1.2,1),       # a defender has it
                                   ((77,32.),(99,36.),1.2,0),       # received by a team mate
                                   ((85,10.),(99,36.),1.2,None),    # a cross
                                   ((77,32.),(99,18.),1.2,None),    # aimed well wide
                                   ((60,32.),(99,34.),1.8,None)):   # from too far out
            with self.subTest(start=start,end=end,touch=touch):
                self.setUp()
                self.s.observe(10,start,0,1)
                self.hide(10,10+dt)
                self.s.observe(10+dt,end,touch,1)
                self.assertEqual(self.shots(),[])

    def test_long_clearance_towards_the_own_goal(self):
        self.s.observe(10,(77,32.),1,1)
        self.s.observe(11.5,(100,34.),None,1)
        self.assertEqual(self.shots(),[])

    def test_ball_kept_in_sight_or_won_by_a_defender(self):
        end = self.carry()
        for i in range(1,6):                                    # dribbled to the line
            self.s.observe(end+i/6,(96+i*1.4,38.),None,1)
        end = self.carry(t=30.)
        self.s.observe(end+.5,(97,36.),1,1)                     # the keeper or a defender has it
        self.hide(end+.5,end+2)
        self.s.observe(end+2,(103,30.),None,1)
        end = self.carry(t=50.)
        self.s.observe(end+1,(64,36.),0,1)                      # played back out
        self.hide(end+1,end+2)
        self.s.observe(end+2,(103,30.),None,1)
        end = self.carry(t=70.)
        self.hide(end,end+5)
        self.s.observe(end+5,(103,30.),None,1)                  # too late
        end = self.carry(t=90.)
        self.hide(end,end+1)
        self.s.observe(end+1,(103,50.),None,1)                  # near the corner flag
        self.assertEqual(self.shots(),[])

    def test_broadcast_cuts_away(self):
        end = self.carry()
        for i in range(1,10):
            self.s.observe(end+1+i/6,None,None,None,True,cut=True)
        self.s.observe(end+4,None,None,1)
        self.assertEqual(self.shots(),[("a",9)])

    def test_frozen_video_flicker_and_late_cut(self):
        end = self.carry()
        for i in range(1,10):
            self.s.observe(end+i/6,None,None,None,True)         # frozen or hidden
        end = self.carry(t=30.)
        for i in (1,2,3):
            self.s.observe(end+i/6,None,None,None,True,cut=True)
        self.s.observe(end+1,None,None,1)                       # play goes on
        for i in range(8,18):
            self.s.observe(end+i/6,None,None,None,True,cut=True)
        end = self.carry(t=50.)
        for i in range(24,40):
            self.s.observe(end+i/6,None,None,None,True,cut=True)
        self.s.observe(end+9,None,None,1)
        self.assertEqual(self.shots(),[])

    def test_defender_in_his_own_box(self):
        for direction in (1,None):
            with self.subTest(direction=direction):
                self.setUp()
                end = self.carry(1,direction)
                self.assertIsNone(self.s.danger(end,1))
                self.hide(end,end+1,direction)
                self.s.observe(end+1,(103,30.),None,direction)
                self.s.observe(end+2,None,None,1)
                self.assertEqual((self.s.done,self.s.dangers),([],[]))

    def scramble(self,before,last,end,direction=1):
        """Touches one by one, then the ball is hidden and seen again at end."""
        self.setUp()
        for i,team in enumerate((*before,last)):
            self.s.observe(10+i*.3,(97+i*.5,38.),team,direction)
        start = 10+len(before)*.3
        self.hide(start,start+.8,direction)
        self.s.observe(start+.8,end,None,direction)
        self.s.observe(start+1.5,None,None,1)
        return self.shots()

    def test_duel_in_front_of_goal_belongs_to_the_attackers(self):
        for direction in (1,None):
            with self.subTest(direction=direction):
                self.assertEqual(self.scramble((0,0,0),1,(104,33.),direction),[("a",8)])

    def test_defender_who_really_has_the_ball_does_not_shoot(self):
        for before,last,end in (((0,0,1),1,(104,33.)),          # he touched it twice
                                ((1,),1,(104,33.)),
                                ((0,),1,(104,33.)),             # too little to judge
                                ((0,0,0),1,(104,18.))):         # put behind, wide of the goal
            with self.subTest(before=before,end=end):
                self.assertEqual(self.scramble(before,last,end),[])

    def fly(self,path,direction=1,extra=((60.,20.),(98.,50.))):
        """Highlights every sixth of a second, among specks that stay put."""
        for i,spot in enumerate(path):
            self.s.flying(10+i/6,[*extra,*([spot] if spot else [])],direction)
        return self.shots()

    def test_shot_in_the_air_without_a_shadow(self):
        path = [(84,34.),(89,33.),(94,32.),(99,31.)]
        self.assertEqual(self.fly(path),[("a",21)])
        self.setUp()
        self.assertEqual(self.fly([(105-x,y) for x,y in path]),[("b",21)])
        self.setUp()
        self.assertEqual(self.fly(path,None),[])                # direction not known yet
        self.s.observe(12,None,None,1)
        self.assertEqual(self.shots(),[("a",21)])

    def test_other_highlights_are_no_shot(self):
        for name,path in (("berhenti",[(94,32.)]*5),
                          ("dua gambar",[(90,33.),(95,32.)]),
                          ("terputus",[(84,34.),(89,33.),None,None,(99,31.)]),
                          ("pelan",[(90+i*2.,34.) for i in range(5)]),
                          ("menjauh",[(99-i*5.,34.) for i in range(4)]),
                          ("umpan silang",[(98.,2.+i*5) for i in range(5)]),
                          ("tidak rata",[(84,34.),(87,38.),(94,30.),(97,35.)]),
                          ("melebar",[(84,40.),(89,44.),(94,48.),(99,52.)])):
            with self.subTest(name):
                self.setUp()
                self.assertEqual(self.fly(path),[])

    def test_specks_in_a_line_while_the_ball_is_elsewhere(self):
        flight = [(84,34.),(89,33.),(94,32.),(99,31.)]
        for name,balls,expected in (("bola dihalau",[(90,23.),(89,29.),(88,32.),(87,35.)],[]),
                                    ("sepatu yang diam",[(90,23.)]*4,[("a",21)]),
                                    ("bola itu sendiri",flight,[("a",21)])):
            with self.subTest(name):
                self.setUp()
                for i,(spot,ball) in enumerate(zip(flight,balls)):
                    self.s.observe(10+i/6,ball,None,1)
                    self.s.flying(10+i/6,[spot],1)
                self.assertEqual(self.shots(),expected)

    def test_ball_laid_for_a_goal_kick_is_no_flight(self):
        # The penalty spot, the ball and a speck beside the post, on one line.
        spots = [[(11.22,33.88)],[(11.22,33.88),(4.92,30.75)],[(11.22,33.88),(4.92,30.75)],
                 [(11.22,33.88),(4.92,30.75),(.95,27.88)]]
        for i,row in enumerate(spots*2):
            self.s.flying(10+i/6,row,-1)
        self.assertEqual(self.shots(),[])

    def test_flying_shot_is_counted_once(self):
        self.fly([(84,34.),(89,33.),(94,32.),(99,31.)])
        end = self.carry(t=11.)
        self.hide(end,end+.8)
        self.s.observe(end+.8,(103,33.),None,1)
        self.assertEqual(len(self.s.done),1)

    def path(self,steps):
        """Time, place and touch of every sighting; attackers are team 1, goal at x=0."""
        self.setUp()
        for t,x,y,touch in steps:
            self.s.observe(t,(x,y),touch,1)
        return self.shots()

    def test_shot_that_flies_past_a_defender(self):
        run = [(10.,17,30.,1),(10.3,15,30.,1),(10.8,11,37.,1),(11.,10,37.,1)]
        self.assertEqual(self.path([*run,(11.33,7,30.,0),(11.5,3,26.,None)]),[("b",10)])
        self.assertEqual(self.path([*run,(11.33,7,30.,0),(11.5,3,26.,0)]),[("b",10)])

    def test_cross_is_not_the_shot_of_the_crosser(self):
        run = [(10.,8,46.,1),(10.2,8,46.,1),(10.4,7,45.,1)]
        ball = [(10.8,7,39.,None),(11.,7,35.,None),(11.2,7,32.,None)]
        self.assertEqual(self.path([*run,*ball,(12.4,3,32.,None)]),[])
        self.assertEqual(self.path([*run,(11.4,3,32.,None)]),[("b",13)])    # hidden all the way

    def test_defender_who_stops_or_carries_the_ball(self):
        run = [(10.,17,30.,1),(10.3,15,30.,1),(10.8,11,37.,1),(11.,10,37.,1)]
        for name,rest in (("berhenti",[(11.33,7,30.,0),(11.5,7,30.,0),(11.7,6.5,30.,0),(12.4,3,30.,None)]),
                          ("pelan",[(11.33,8,36.,0),(11.8,6,34.,0),(12.6,3,32.,None)]),
                          ("ke luar",[(11.33,12,30.,0),(11.5,16,26.,None)]),
                          ("melebar",[(11.33,7,30.,0),(11.5,4,14.,None)]),
                          ("digiring",[(11.3,8,37.,None),(11.6,6,37.,None),(11.9,4,37.,None)])):
            with self.subTest(name):
                self.assertEqual(self.path([*run,*rest]),[])

    def test_seen_shot_is_not_counted_again(self):
        end = self.carry()
        for i,x in enumerate((96.2,100.,103.8),1):
            self.s.observe(end+i/6,(x-3,34),None,1)
        for i in range(8,20):
            self.s.observe(end+i/6,None,None,None,True,cut=True)
        self.assertEqual(len(self.s.done),1)

    def test_replay_of_a_shot_is_not_another_shot(self):
        for cut,later,expected in ((True,10,1),(False,10,2),(True,16,2)):
            shots = ShotTracker()
            for start in (0,later):
                for i in range(5):
                    shots.observe(start+i*.2,(84+4*i,34),None,1)
                shots.observe(start+2,None,None,None,True,False,cut)
            self.assertEqual(len(shots.done),expected,(cut,later))

    def cross(self,replay,step=8.,end=34):
        shots = ShotTracker()
        for i in range(12):
            shots.observe(i/6,(100,62),0 if i==11 else None,1)
        y,t = 62.,11/6
        while y-step*.75>=end:
            y,t = y-step*.75,t+1/6
            shots.observe(t,(101,y),None,1)
        for i in range(1,48):
            stop = replay and i/6>=replay
            shots.observe(t+i/6,None,None,1 if not stop else None,bool(stop),cut=bool(stop))
        shots.observe(t+9,None,None,1)
        return [k for _,k,_ in shots.done]

    def test_attempt_after_a_cross_is_told_by_the_replay(self):
        self.assertEqual(self.cross(4),["a"])
        self.assertEqual(self.cross(None),[])           # cleared, play goes on
        self.assertEqual(self.cross(7),[])              # that replay shows something else
        self.assertEqual(self.cross(4,step=2.),[])      # rolled, not crossed
        self.assertEqual(self.cross(4,end=48),[])       # never came in front of goal

    def test_shot_from_close_in_that_flew_over(self):
        """CZE-POR: from 7 metres to the line in a third of a second, then a replay."""
        def dart(start,end,replay,side=-1,crowd=True):
            shots = ShotTracker()
            if not crowd:
                shots.follow_melee = lambda *_:None             # the other rule for a cut
            place = lambda x,y:(x if side==-1 else 105-x,y)
            shots.observe(10.,place(*start),None,side)
            shots.observe(10.17,None,None,side)
            shots.observe(10.34,place(*end),None,side)
            for i in range(1,40):
                stop = bool(replay) and i/6>=replay
                shots.observe(10.34+i/6,None,None,None if stop else side,stop,cut=stop)
            shots.observe(18.,None,None,side)
            return [k for _,k,_ in shots.done]
        for side in (-1,1):                                     # the left goal and the right one
            self.assertEqual(dart((7.1,37.),(1.7,29.9),2.9,side),["a"])
        self.assertEqual(dart((7.1,37.),(1.7,29.9),None),[])    # play went on
        self.assertEqual(dart((3.5,31.),(1.5,36.),2.9,crowd=False),[])      # loose on the goal line
        self.assertEqual(dart((7.1,37.),(6.,29.),2.9,crowd=False),[])       # across the goal, not at it

    def test_shot_pushed_round_the_post(self):
        """USA-NOR: shot from 9 metres, saved, and out beside the goal."""
        seen = ((36.77,9.2,22.3),(37.95,3.,34.5),(38.46,2.,39.9),(38.63,1.5,42.5),(38.79,1.3,42.8),(39.13,.1,47.))
        def play(seen,replay,side=-1,touch=None):
            shots = ShotTracker()
            for t,x,y in seen:
                shots.observe(t,(x if side==-1 else 105-x,y),touch if t==37.95 else None,side)
            t = seen[-1][0]
            for i in range(1,40):
                stop = bool(replay) and i/6>=replay
                shots.observe(t+i/6,None,None,None if stop else side,stop,cut=stop)
            shots.observe(t+8,None,None,side)
            return [k for _,k,_ in shots.done]
        for side in (-1,1):
            self.assertEqual(play(seen,2.2,side),["a"])
        self.assertEqual(play(seen,None),[])                    # play went on
        self.assertEqual(play(seen,2.2,touch=1),[])             # a defender played it out
        wing = ((279.92,12.1,12.4),(280.42,8.,25.7),(280.93,5.1,34.9),(281.43,2.8,41.),(281.93,.4,46.2))
        self.assertEqual(play(wing,3.),[])                      # a cross everybody missed

    def free_kick(self,replay,team=0,end=17):
        shots = ShotTracker()
        for i in range(6):
            shots.observe(i/6,(75,30),team,1)
        for i in range(1,17):
            shots.observe(5/6+i/6,(75+30*i/16,30+(end-30)*i/16),None,1)
        t = 5/6+16/6
        for i in range(1,48):
            stop = bool(replay) and i/6>=replay
            shots.observe(t+i/6,None,None,None if stop else 1,stop,cut=stop)
        shots.observe(t+9,None,None,1)
        return [k for _,k,_ in shots.done]

    def test_free_kick_wide_of_the_goal(self):
        self.assertEqual(self.free_kick(3.3),["a"])
        self.assertEqual(self.free_kick(None),[])       # out for a goal kick, no replay
        self.assertEqual(self.free_kick(3.3,team=1),[]) # the defenders' own ball
        self.assertEqual(self.free_kick(3.3,end=4),[])  # a pass to the corner flag

    def test_dribble_up_to_the_goal_line(self):
        for depth,later,expected in ((6.6,3.9,1),(12,3.9,0),(6.6,5,0)):
            shots = ShotTracker()
            for i in range(8):
                shots.observe(i/6,(105-depth-(7-i)*.6,42),0,1)
            shots.observe(7/6+later,(103.7,28),None,1)
            self.assertEqual(len(shots.done),expected,(depth,later))

    def test_goal_adds_the_unseen_shot_once(self):
        self.s.scored(100,"b")
        self.s.scored(101,"b")
        self.assertEqual([k for _,k,_ in self.s.done],["b"])
        stats = self.s.stats(110)
        self.assertEqual((stats["tembakan_b_laga"],stats["tembakan_dekat_b_laga"]),(1,0))


class LineTests(unittest.TestCase):
    def setUp(self):
        self.shots = ShotTracker()
        self.p = NS(paused="",story=GoalStory(),sure_direction=lambda:1,corners=NS(done=[]),
                    shots=self.shots,results=ShotResults(),chances=ChanceTracker(),weak=WeakSpots(),
                    entries=NS(events=[]),attacks=NS(done=[]),
                    tracker=NS(direction=1,teams=("Merah","Putih"),
                               orientation=NS(manual=False,confirmed=True,conflict=False)))

    def text(self,now):
        return chance_text(self.p,["Merah","Putih"],now)[0]

    def test_danger_then_shot_then_the_usual_line(self):
        for i in range(4):
            self.shots.observe(10+i/6,(94+i,36.),0,1)
        self.p.last = 10.5
        self.p.possession = NS(history=[NS(time=10.5,seen=True,owner=0)])
        self.assertEqual(self.text(10.6),"BAHAYA:  Merah pegang bola di depan gawang, 8 meter")
        self.p.tracker.orientation.conflict = True
        self.assertIn("belum cukup",self.text(10.6))
        self.p.tracker.orientation.conflict = False
        self.shots.observe(11.5,(103.,30.),None,1)
        self.assertTrue(self.text(11.6).startswith("TEMBAKAN Merah!"))
        self.assertIn("belum cukup",self.text(16))

    def test_danger_expires_on_missing_ball_or_turnover(self):
        for i in range(4):
            self.shots.observe(10+i/6,(94+i,36.),0,1)
        self.p.last = 10.5
        for seen,owner in ((False,0),(True,1),(True,-1)):
            self.p.possession = NS(history=[NS(time=10.5,seen=seen,owner=owner)])
            self.assertNotIn("BAHAYA",self.text(10.6))
        self.p.possession = NS(history=[NS(time=10.5,seen=True,owner=0)])
        reading = NS(team=None,level="tenang")
        self.assertNotIn("BAHAYA",chance_text(self.p,["A","B"],10.6,reading)[0])

    def test_goal_on_the_board_counts_for_the_last_attacker(self):
        board = NS(score=(0,0),last_goal_at=None,team_order=lambda p:None,
                   display_names=lambda:("DEN","NOR"),shown_clock=lambda:"69:37",
                   observe_scorer=lambda *a:None)
        watch = GoalWatch(board)
        self.p.form = NS(unseen_goals={})
        self.p.entries.events.append((80.,"b"))
        board.score,board.last_goal_at = (1,0),100
        row = watch.poll(self.p,100.)
        self.assertEqual(row["tim"],"")
        self.assertEqual([k for _,k,_ in self.shots.done],["b"])
        self.assertEqual(self.p.weak.goals,[(80.,0)])

    def test_goal_without_any_attack_seen(self):
        board = NS(score=(0,0),last_goal_at=None,team_order=lambda p:None,
                   display_names=lambda:("DEN","NOR"),shown_clock=lambda:"69:37")
        watch = GoalWatch(board)
        board.score,board.last_goal_at = (1,0),100
        self.assertTrue(watch.poll(self.p,100.))
        self.assertEqual(self.shots.done,[])


if __name__ == "__main__":
    unittest.main()
