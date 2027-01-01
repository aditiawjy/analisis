import unittest
from math import hypot
from types import SimpleNamespace as NS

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

    def melee(self,path,after=(),cut=1.2,pause=1.4,step=.22,touch=1):
        """The ball in a crowd in front of the left goal, then a cut."""
        s = ShotTracker()
        t = 10.
        for p in path:
            s.observe(t,p,touch,-1)
            t += step
        for p in after:
            s.observe(t,p,None,-1)
            t += step
        t += cut
        for k in range(int(pause/.2)+1):
            s.observe(t+.2*k,None,None,-1,True,False,True)
        return [(k,round(d)) for _,k,d in s.done]

    def test_a_ball_lost_in_a_crowd_before_a_cut_was_a_shot(self):
        # Marseille's goals against Monaco: only defenders seemed near the ball.
        path = (8.,21.),(6.9,22.5),(8.6,25.6),(10.,28.5),(7.7,29.8)
        self.assertEqual(self.melee(path),[("a",9)])
        self.assertEqual(self.melee(path,after=[(24.,33.)]),[("a",9)])   # one stray spot
        self.assertEqual(self.melee(path,after=[(16.,33.),(24.,33.)]),[])  # cleared
        self.assertEqual(self.melee(path,cut=4),[])                       # long gone
        self.assertEqual(self.melee(path,pause=.4),[])                    # a flicker
        # Seen rolling out beside the goal: a corner, or a cross that was missed.
        self.assertEqual(self.melee([(8.,25.7),(5.1,34.9),(2.8,41.)],after=[(.4,46.2)]),[])

    def test_a_single_spot_on_the_goal_line_is_no_melee(self):
        """NED - MEX, 64:49: found once next to the keeper, before a substitution."""
        self.assertEqual(self.melee([(1.,33.)]),[])
        self.assertEqual(len(self.melee([(9.,30.),(1.,33.)])),1)

    def test_a_close_up_on_the_grass_is_no_play(self):
        """ENG against AUT, 28:18: KANE heads wide, and his back before the grass passed for play."""
        for people,shots in (([],["a"]),([1]*8,[])):
            p = MatchPatterns()
            p.shots.observe(9.5,(98.1,36.),None,1)
            p.shots.observe(10.,(102.1,33.9),None,1)
            p.tracker = NS(teams=("Merah","Putih"),direction=1,orientation=NS(manual=True,settled=True,conflict=False),
                           body=NS(people=people,ball=NS(),pitch=NS(view=None)))
            p.possession.history.append(NS(seen=False,absolute=None,lateral=None))
            for t in (11.,11.2):
                p.follow_shots(None,t,True,True)
            for k in range(8):
                p.follow_shots(None,11.4+.2*k,False)
            self.assertEqual([k for _,k,_ in p.shots.done],shots)

    def test_the_cut_after_a_melee_may_flicker_once(self):
        # AS Monaco's third goal: one picture of the pitch between two cuts.
        def play(gap):
            s = ShotTracker()
            for t,p in ((10.,(95.4,19.9)),(10.5,(98.1,28.1))):
                s.observe(t,p,None,1)
            for t in (12.4,12.6):
                s.observe(t,None,None,1,True,False,True)
            s.observe(12.6+gap/2,None,None,1)
            for k in range(8):
                s.observe(12.6+gap+.2*k,None,None,1,True,False,True)
            return [k for _,k,_ in s.done]
        self.assertEqual(play(.44),["a"])
        self.assertEqual(play(.8),[])

    def test_a_ball_seen_drifting_to_the_line_was_not_lost_at_the_kick(self):
        # POL-NOR 61': poked away, up in the air and brought down by a defender.
        def play(*between):
            s = ShotTracker()
            s.observe(10.,(90.5,28.8),0,1)
            for t,p in between:
                s.observe(t,p,None,1)
            s.observe(11.9,(101.,20.3),None,1)
            return [k for _,k,_ in s.done]
        self.assertEqual(play(),["a"])
        self.assertEqual(play((10.9,(96.,18.2)),(11.1,(97.8,21.4)),(11.4,(97.6,22.9))),[])

    def test_a_save_that_bounces_to_the_wing_is_still_a_shot(self):
        # PSG-VAL 1245: seen beside the box again before the keeper is seen lying.
        def play(*path):
            s = ShotTracker()
            for t,p in path:
                s.observe(t,p,None,-1)
            for t in (12.3,12.5):
                s.dived(t,-1,-1)
            return [k for _,k,_ in s.done]
        front = (10.,(13.,45.6)),(10.3,(12.1,43.8))
        self.assertEqual(play(*front,(10.5,(6.,39.7)),(11.6,(13.,18.7))),["a"])
        self.assertEqual(play(*front,(11.6,(13.,18.7))),[])      # crossed to the other wing

    def test_a_goal_kick_shown_from_nearby_is_no_shot(self):
        # POL-NOR 86': the ball lies still before the broadcast shows the keeper.
        self.assertEqual(self.melee([(4.9,26.7)]*7),[])
        self.assertEqual(self.melee([(4.9,26.7)]),[])

    def test_header_slower_than_a_kick(self):
        # ESP-ARG: headed on from close in, straight to the diving keeper.
        def play(team,path,step=.17):
            shots = ShotTracker()
            shots.observe(10,(92.,19.1),team,1)
            shots.observe(10.2,(89.7,18.8),None,1)
            for k,p in enumerate(path):
                shots.observe(11.7+k*step,p,None,1)
            return [key for _,key,_ in shots.done]
        header = (95.5,22.9),(98.3,24.7),(100.8,25.9)
        self.assertEqual(play(0,header),["a"])
        self.assertEqual(play(1,header),[])                     # a defender had it
        self.assertEqual(play(0,header,.21),[])                 # a pass, not a shot
        self.assertEqual(play(0,((95.5,22.9),(98.2,21.2),(100.8,19.5))),[])

    def test_keeper_on_the_ground_after_a_ball_in_front_of_goal(self):
        # BEL-ESP: one on one, turned away; the shot itself was never seen.
        def play(ball,dives,touch=None,direction=1,later=None):
            shots = ShotTracker()
            for k,p in enumerate(ball):
                shots.observe(10+k*.25,p,touch,direction)
            for t in dives:
                shots.observe(t,None,None,direction)
                shots.dived(t,1,direction)
            if later:
                shots.observe(dives[-1]+1,None,None,later)
            return [(key,round(t,2)) for t,key,_ in shots.done]
        front = (86.,30.),(88.,30.),(90.,30.),(91.,30.)
        self.assertEqual(play(front,(11.5,11.75,12.,12.25)),[("a",10.75)])      # one shot, not four
        self.assertEqual(play(front,(11.5,)),[])                                # he only bent down
        self.assertEqual(play(front,(14.5,14.75)),[])                           # long after
        self.assertEqual(play(front,(11.5,11.75),1),[])                         # his own team had it
        self.assertEqual(play(((90.,55.),(94.,52.),(97.,50.)),(11.5,11.75)),[]) # a cross he came for
        self.assertEqual(play(((60.,30.),(62.,30.)),(11.5,11.75)),[])
        self.assertEqual(play(front,(11.5,11.75),None,None,-1),[("b",10.75)])   # direction known later

    def test_cross_seen_only_on_both_wings_needs_a_replay(self):
        # ESP-ARG: volleyed in front of goal while the ball could not be seen.
        def play(first,cut):
            shots = ShotTracker()
            shots.observe(10,first,None,1)
            for t,p in ((11.68,(104.4,47.)),(11.85,(101.9,50.2)),(12.02,(101.5,49.3))):
                shots.observe(t,p,None,1)
            for k in range(12):
                shots.observe(12.3+k*.2,None,None,1,stop=cut,cut=cut)
            return [key for _,key,_ in shots.done]
        self.assertEqual(play((101.7,18.5),True),["a"])
        self.assertEqual(play((101.7,18.5),False),[])
        self.assertEqual(play((101.7,40.),True),[])

    def test_back_pass_before_the_direction_is_known(self):
        # ATM-OSA: a defender wins the ball, keeps it and plays it to his keeper.
        def play(direction,touches,later):
            shots,t = ShotTracker(),10.
            for x,team in zip((26.8,25.5,24.9,24.2,23.6,23.,22.5,21.8),touches):
                shots.observe(t,(x,49.),team,direction)
                t += .17
            for x,y in ((19.,46.),(16.2,43.8),(13.4,41.6),(10.6,39.4),(7.8,37.2)):
                shots.observe(t,(x,y),None,direction)
                t += .17
            shots.observe(t+1,None,None,later)
            return [key for _,key,_ in shots.done]
        steal,attack = (1,1,None,0,0,0,0,0),(0,0,None,1,1,1,1,1)
        for direction in (None,1):
            self.assertEqual(play(direction,steal,1),[])
            self.assertEqual(play(direction,attack,1),["b"])
        self.assertEqual(play(None,steal,-1),["a"])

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

    def test_a_cross_along_the_goal_line_is_no_goal(self):
        """PSG - VAL, 91:46: from the far wing past everybody."""
        for wing,shots in (([(99.,7.5),(101.,9.)],[]),([(99.,20.),(101.,24.)],[("a",15)])):
            self.setUp()
            self.feed([(87.,37.),None,*wing,None,(104.7,28.),(104.7,33.)],step=.25)
            self.assertEqual(self.shots(),shots)

    def test_the_keeper_dives_on_a_long_ball_back(self):
        """TOR - RSO, 73:31: MONREAL's side played it back over 25 metres, ZAZA ran after it."""
        for team,shots in ((1,0),(0,1)):
            s = ShotTracker()
            for k in range(4):
                s.observe(10+k*.2,(76.,50.),team,1)
            for k,x in enumerate((82.,87.,90.,92.,94.)):
                s.observe(11.2+k*.3,(x,34.),None,1)
            for t in (13.4,13.6,13.8):
                s.observe(t,None,None,1)
                s.dived(t,1,1)
            self.assertEqual(len(s.done),shots)

    def test_ball_behind_the_line_beside_the_goal(self):
        end = self.feed([(87,25.6),(89.9,24.4)])
        self.feed([(104.7,10),(104.7,10),(104.7,10)],end+1)
        self.assertEqual(self.shots(),[])

    def test_jump_after_losing_the_ball_has_no_speed(self):
        self.feed([(90,34),(94,34),(98,34)],broken=(1,2))
        self.assertEqual(self.shots(),[])

    def placed(self,start,end,speed=25.,seen=lambda q:True,touch=None,still=1.):
        """A ball that lies still, is kicked, and stays at end for a moment."""
        self.setUp()
        t = 0.
        while t<still:
            self.s.observe(t,start,touch,1)
            t += .1
        last = hypot(end[0]-start[0],end[1]-start[1])/speed
        for i in range(1,30):
            q = min(1,i*.1/last)
            point = tuple(a+(b-a)*q for a,b in zip(start,end)) if seen(q) and i*.1<last+.4 else None
            self.s.observe(t+i*.1,point,None,1)
        return self.shots()

    def test_free_kick_high_over_the_wall(self):
        # Seen on a match: the map drifts, and the ball is lost on its way.
        def play(flight,lay=(79.3,45.9)):
            self.setUp()
            for i,drift in enumerate((.3,.3,.3,.1,0,0,0,-.2,-.3)):
                self.s.observe(10+i/6,(lay[0]+drift,lay[1]+2*drift),None,-1)
            for i,(p,broken) in enumerate(flight):
                self.s.observe(12+i/6,p,None,-1,broken=broken)
            return self.shots()
        hidden = [(None,False),((82.8,38.5),False),(None,False),(None,True)]
        self.assertEqual(play([*hidden,((100.7,21.4),False),((103.4,23.3),False)]),[("b",28)])
        self.assertEqual(play([*hidden,((100.7,21.4),False)]),[])                  # once only
        self.assertEqual(play([*hidden,((88.,20.),False),((90.,18.),False)]),[])   # laid off wide
        self.assertEqual(play([*[(None,False)]*10,((100.7,31.4),False),((103.4,33.3),False)]),[])  # slow

    def test_defender_meets_a_cross_and_plays_it_to_his_keeper(self):
        def play(*start):
            self.setUp()
            for i,p in enumerate(start):
                self.s.observe(10+i/6,p,1,-1)
            t = 11.
            self.s.observe(t,(95.2,37.5),0,-1)
            self.s.observe(t+.17,(97.,36.6),None,-1)
            self.s.observe(t+.33,(100.,33.8),None,-1)
            self.s.observe(t+.84,(103.8,34.6),None,-1)
            return self.shots()
        self.assertEqual(play((86.6,64.7),(88.2,64.1),(88.7,64.1)),[])
        # Beside him it was a duel, and the nearest player may be the wrong one.
        self.assertEqual(play((96.,42.),(96.,41.),(96.,40.)),[("b",10)])

    def test_shot_by_an_unseen_player_needs_a_replay(self):
        def play(start,end,gap=.5,wait=3.,replay=True,touch=None,broken=False):
            self.setUp()
            self.s.observe(10.,start,None,-1)
            self.s.observe(10+gap,end,touch,-1,broken=broken)
            for i in range(12):
                self.s.observe(10+gap+wait+i/6,None,None,-1,replay,cut=replay)
            return self.shots()
        # Attackers are team a at the goal x=0.
        self.assertEqual(play((14.,26.9),(2.4,14.3)),[("a",16)])
        self.assertEqual(play((14.,26.9),(2.4,14.3),replay=False),[])
        self.assertEqual(play((14.,26.9),(2.4,14.3),wait=9.),[])        # something else is shown
        self.assertEqual(play((14.,26.9),(2.4,14.3),gap=1.),[])         # rolled there
        self.assertEqual(play((14.,26.9),(2.4,14.3),broken=True),[])    # found elsewhere
        self.assertEqual(play((14.,26.9),(14.,14.)),[])                 # sideways
        self.assertEqual(play((5.,31.),(1.,20.)),[])                    # keeper or goal kick

    def test_defender_lunges_as_the_attacker_shoots(self):
        run = [(10.4,41.),(9.6,41.)]
        def play(blocked,end,wait=.2):
            self.setUp()
            t = 10.
            for p,touch in ((run[0],1),(run[1],1),((7.3,40.7),0),*blocked):
                self.s.observe(t,p,touch,1)
                t += .17
            self.s.observe(t-.17+wait,end,None,1)
            return self.shots()
        self.assertEqual(play((),(2.8,34.7)),[("b",12)])
        self.assertEqual(play((),(2.8,34.7),1.2),[])                    # too slow
        self.assertEqual(play((((7.,40.5),0),),(2.8,34.7)),[])          # he has the ball
        self.assertEqual(play((),(3.,47.)),[])                          # away from the goal

    def over_the_bar(self,cut,after=()):
        self.setUp()
        for t,p,touch in ((10.,(15.1,45.2),1),(10.15,(13.8,44.8),1),(10.5,(12.9,44.1),None),
                          (10.8,(8.4,37.3),None),(11.,(6.6,34.1),None),*after):
            self.s.observe(t,p,touch,1)
        for i in range(1,60):
            t = 11.3+i*.15
            stop = cut is not None and t>=11.+cut
            self.s.observe(t,None,None,1,stop,cut=stop)
        return self.shots()

    def test_shot_over_the_bar_is_told_by_the_close_up(self):
        self.assertEqual(self.over_the_bar(3.5),[("b",18)])
        self.assertEqual(self.over_the_bar(None),[])
        self.assertEqual(self.over_the_bar(7),[])
        # A pass across: somebody has it, and play goes on for a while.
        self.assertEqual(self.over_the_bar(3.9,((11.2,(9.5,30.),0),(11.3,(12.,27.),0))),[])

    def test_free_kick_from_close_to_the_goal_line(self):
        for start in ((101,49),(99,20),(103,44),(96,57),(85,34)):
            for name,seen in dict(all=lambda q:True,only_at_the_goal=lambda q:q>.8).items():
                for touch in (None,0):
                    with self.subTest((start,name,touch)):
                        shots = self.placed(start,(103.6,35),seen=seen,touch=touch)
                        self.assertEqual([k for k,_ in shots],["a"])
                        self.assertAlmostEqual(shots[0][1],hypot(105-start[0],start[1]-34),delta=3)

    def test_free_kick_that_is_no_shot(self):
        cases = dict(cross=((98,54),(97,36)),cross_to_the_keeper=((96,55),(100.5,36)),
                     corner=((104.7,67.5),(103.5,36)),corner_far=((104.7,.5),(103.5,34)),
                     short_pass=((99,20),(97,27)),
                     back_pass=((90,50),(70,40)))
        for name,(start,end) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.placed(start,end),[])
        self.assertEqual(self.placed((101,49),(103.6,35),speed=8),[])       # rolled along
        # The penalty spot looks like a ball lying still.
        self.assertEqual(self.placed((94,34),(103,36),seen=lambda q:q==1),[])

    def test_open_play_from_a_narrow_angle(self):
        run = [(92,54),(94.4,50.2),(96.8,46.4),(99.2,42.6),(101.6,38.8),(103.8,35.4)]
        self.feed(run,2)
        self.assertEqual([k for k,_ in self.shots()],["a"])
        self.setUp()
        self.feed([(101,56),(101,51),(101.1,46),(101.1,41),(101.2,36)],2)   # a cross along the line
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

    def test_the_keepers_name_corrects_the_team_of_a_waiting_shot(self):
        self.s.waiting = [(10.,-1,24.,1)]       # guessed while the direction was unknown
        self.s.last[-1] = self.s.shown[-1] = 10.
        self.s.add(10.6,-1,18.,None)
        self.s.observe(17.,None,None,-1)
        self.assertEqual(self.s.done,[(10.,"a",24.)])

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
