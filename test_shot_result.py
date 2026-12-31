import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from match_patterns import MatchPatterns
from pitch_mapper import Projection
from ringkasan import results_seen
from shot_result import LastView, ShotResults, at_body, beside, find_keeper, keeper_down, result_text


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.r = ShotResults()

    def play(self,ball,held=(),shot=10.,key="a",direction=1,step=1/6,stop=None,near=()):
        """ball holds depths and widths in front of the goal, None while hidden."""
        side = direction if key=="a" else -direction
        for i in range(70):
            p = ball[i] if i<len(ball) else None
            if p:
                p = (105-p[0] if side==1 else p[0]),p[1]
            t = 10+i*step
            self.r.observe(t,p,i in held,[(shot,key,12.)] if i>=2 else [],direction,stop is not None and i>=stop,i in near)
        return self.r.results[shot,key]

    def test_past_the_post_or_over_the_bar(self):
        # Both measured on real shots; the second one came back off the wall behind the goal.
        self.assertEqual(self.play([(15,41),(13,39),(7,30),(5,26),(2,22)]),"melenceng")
        self.r = ShotResults()
        hidden = [None]*9
        self.assertEqual(self.play([(8,21),(4,19),*hidden,(2,32),(4,36),(5,42),(6,37)],key="b"),"melenceng")

    def test_ball_back_after_it_was_hidden_is_not_a_save(self):
        hidden = [None]*9
        self.assertEqual(self.play([(10,41),(7,38),(3,35),*hidden,(3,32),(6,34),(9,38)],held=(2,)),"tak_jelas")

    def test_goal_waits_for_the_board(self):
        ball = [(18,35),(15,33),None,(3,27)]+[None]*8+[(0,37),(1,36),(1,36)]
        self.assertEqual(self.play(ball),"tak_jelas")
        self.r.scored(12,"a",[(10.,"a",12.)],20)
        self.assertEqual(self.r.results[10.,"a"],"gol")
        self.assertEqual(self.r.latest(22),("a","gol"))
        self.assertIsNone(self.r.latest(40))

    def test_goal_known_before_the_ball_was_judged(self):
        shots = [(10.,"a",12.)]
        self.r.observe(10.2,(95,34),False,shots,1)
        self.r.scored(10.,"a",shots,11)
        self.r.observe(15,None,False,shots,1)
        self.assertEqual(self.r.results[10.,"a"],"gol")

    def test_parried_by_the_keeper_or_blocked_by_somebody(self):
        ball = [(14,36),(9,35),(4,34),(6.5,36),(9,39),(12,42)]
        self.assertEqual(self.play(ball,held=(2,)),"ditepis")
        self.r = ShotResults()
        self.assertEqual(self.play(ball,key="b"),"mental")

    def test_caught(self):
        ball = [(14,36),(8,35),*[(3,34)]*9]
        self.assertEqual(self.play(ball,held=range(2,11)),"ditangkap")
        self.r = ShotResults()
        self.assertEqual(self.play(ball),"tak_jelas")
        self.r = ShotResults()
        self.assertEqual(self.play(ball,held=(2,3)),"tak_jelas")       # it only passed him

    def test_caught_and_thrown_out(self):
        # Measured on two real catches: the ball is hidden in his arms for 2.2 and 4 seconds.
        shot,thrown = [(25,41),(22,36),(13.5,33),(5,29)],[(8,31),(10,33),(14,20),(17,8),(21,8),(25,10)]
        self.assertEqual(self.play(shot+[None]*13+thrown,near=(17,)),"ditangkap")
        self.r = ShotResults()
        self.assertEqual(self.play([(22,29),(12.5,28)]+[None]*24+[(12.6,30),(15,28),(20,24),(25,25)],
                                   near=(26,),key="b"),"ditangkap")

    def test_a_lone_wrong_find_does_not_hide_the_catch(self):
        shot = [(18.8,36.3),(14.4,33.3),(9.6,30),(6.5,29.3)]
        self.assertEqual(self.play(shot+[None]*7+[(19.7,42.5)]+[None]*4+
            [(8.9,35.8),None,(10.2,28.1),(12.7,23.9),(15.7,17.7),(19.2,7.8),(23.2,9),(27.8,12.8)],near=(16,)),"ditangkap")

    def test_not_a_throw_by_the_keeper(self):
        shot,hidden = [(25,41),(22,36),(13.5,33),(5,29)],[None]*13
        cases = dict(elsewhere=dict(ball=shot+hidden+[(8,31),(14,20),(21,8)]),
                     off_the_wall=dict(ball=shot+[None]*8+[(2,32),(4,36),(9,40),(12,41)],near=(12,)),
                     stays=dict(ball=shot+hidden+[(3,31),(4,31),(5,32),(6,32)],near=(17,)),
                     goal_kick=dict(ball=shot+hidden+[(5.5,41)]*5+[(8,38),(14,33),(20,29)],near=range(17,22)),
                     goal_kick_hidden=dict(ball=shot+hidden+[(5.5,43)]*6+[None]*6+[(8,40),(14,35),(20,29)],near=range(17,23)),
                     after_a_cut=dict(ball=shot+hidden+[(8,31),(14,20),(21,8)],near=(17,),stop=10))
        for name,case in cases.items():
            with self.subTest(name):
                self.r = ShotResults()
                self.assertEqual(self.play(**case),"tak_jelas")

    def restart(self,laid,held=(),pause=(3.,18.),wait=0.,corner=None,key="a",falls=()):
        """A shot that is lost from sight, a replay, and then the ball at these places; seconds after the shot."""
        t,shots = 10.,[(10.,key,12.)]
        while t<60:
            i = round((t-10-pause[1]-wait)*5)
            p = laid[i] if 0<=i<len(laid) else (8,41) if t==10 else None
            stop = pause[0]<t-10<=pause[1]
            self.r.observe(t,p and (105-p[0] if key=="a" else p[0],p[1]),i in held,shots,1,stop)
            for after,side in falls:
                if round(t-10,1)==after:
                    self.r.fell(t,side)
            if corner and round(t-10,1)==corner[0]:
                self.r.corner(t,corner[1],t)
            t = round(t+.2,1)
        return self.r.results[10.,key]

    def test_restart_after_the_replay_tells(self):
        """GHA - ROU, 73:02: the ball lay on the corner of the goal area for 2.5 seconds."""
        kick = [(5.8,43)]*12
        cases = dict(goal_kick=(dict(laid=kick,held=(1,2)),"melenceng"),
                     other_goal=(dict(laid=kick,key="b"),"melenceng"),
                     in_his_arms=(dict(laid=kick,held=range(12)),"tak_jelas"),
                     rolling=(dict(laid=[(4+.3*i,40) for i in range(12)]),"tak_jelas"),
                     too_short=(dict(laid=kick[:4]),"tak_jelas"),
                     lost_for_a_moment=(dict(laid=kick[:3]+[None]*6+kick[:3]),"melenceng"),
                     elsewhere_after_it=(dict(laid=kick[:3]+[None]*6+[(4,30)]*3),"tak_jelas"),
                     penalty=(dict(laid=[(11,34)]*12),"tak_jelas"),
                     no_break=(dict(laid=kick,pause=(0,0),wait=12),"tak_jelas"),
                     play_went_on=(dict(laid=kick,wait=14),"tak_jelas"),
                     corner=(dict(laid=[],corner=(20.,"a")),"mental"),
                     corner_of_the_others=(dict(laid=[],corner=(20.,"b")),"tak_jelas"))
        for name,(case,kind) in cases.items():
            with self.subTest(name):
                self.r = ShotResults()
                self.assertEqual(self.restart(**case),kind)

    def test_a_corner_after_the_keeper_dived_is_a_parry(self):
        """TOT - LIV, 19:15: he tipped the ball wide, and it was lost from sight on the way."""
        down = [(1.2,1),(1.4,1),(1.6,1)]
        for falls,kind in ((down,"ditepis"),(down[:1],"mental"),([(t,-1) for t,_ in down],"mental"),
                           ([(t+5,1) for t,_ in down],"mental")):
            self.r = ShotResults()
            self.assertEqual(self.restart([],corner=(20.,"a"),falls=falls),kind)
        for touched,falls,kind in ((True,down[:1],"ditepis"),(True,[],"mental")):
            self.r = ShotResults()
            with patch.object(self.r,"observe",side_effect=lambda t,p,held,*rest,r=self.r.observe:
                              r(t,(104,34) if t==11. else p,held or touched and t==11.,*rest)):
                self.assertEqual(self.restart([],corner=(20.,"a"),falls=falls),kind)
        self.r = ShotResults()
        self.assertEqual(self.restart([],falls=down),"tak_jelas")       # without the corner nobody knows

    def test_he_turned_it_round_the_post(self):
        """Measured: BAR - RSO, 46:36, and LEI - MUN, 56:17. He stood up again at once or lay unseen."""
        first = [(10,31.4),None,None,(5.1,31.9),(2.9,31.6),(2.3,31.5),(1.7,32.1),(1.,32.6),(.1,34.2)]
        other = [(15,29.6),None,(11,28.8),(9.2,28.3),(6.5,28.1),(3,28.2),*[None]*5,(1.4,23.8),(1.1,22.5),(1,21.5),(.9,21.1),(.9,20.6)]
        for ball,at,kind in ((first,(3,),"ditepis"),(other,(5,),"ditepis"),(first,(),"tak_jelas")):
            self.r = ShotResults()
            self.assertEqual(self.play(ball,held=at,step=.1),kind)
        straight = [(15-1.6*i,33+.1*i) for i in range(10)]         # it only flew past him
        self.r = ShotResults()
        self.assertNotEqual(self.play(straight,held=(6,),step=.1),"ditepis")

    def test_a_corner_after_a_ball_on_its_way_in(self):
        """Measured: BAR - RSO, 52:38. Nobody saw the keeper touch it, but nobody else was left."""
        ball = [(8.1,42.1),(6.2,40.8),(4.5,39.2),(3.3,38.7)]
        past = [(8.1,42.1),(6.2,42.2),(4.5,42.3),(3.3,42.4)]
        for path,near,kind in ((ball,True,"ditepis"),(ball,False,"mental"),(past,True,"mental")):
            self.r = ShotResults()
            for i in range(200):
                t = round(9.7+i*.1,1)
                p = path[i] if i<4 else None
                self.r.observe(t,p and (105-p[0],p[1]),False,[(10.,"a",6.)] if i>=6 else [],1,i>14,near and i in (2,3))
            self.r.corner(29.,"a",29.)
            self.assertEqual(self.r.results[10.,"a"],kind)

    def test_one_picture_is_no_break(self):
        shots = [(10.,"a",12.)]
        for i in range(250):
            t = 10+i/5
            p = (97,41) if i==0 else (99.2,43) if 175<=i<190 else None
            self.r.observe(t,p,False,shots,1,i in (45,95,145))
        self.assertEqual(self.r.results[10.,"a"],"mental")          # not wide: play never stopped

    def test_a_goal_kick_taken_at_once(self):
        """GER - TUR, 30 December 2026: after the replay it lies on its spot for less than a second."""
        def laid(place,n=6,**more):
            self.r = ShotResults()
            return self.restart([place]*n,**more)     # the first one falls in the break
        self.assertEqual(laid((4.9,30.9)),"melenceng")
        self.assertEqual(laid((5.,35.5),key="b"),"melenceng")
        self.assertEqual(laid((5.,35.5),held=range(6)),"tak_jelas")     # in his arms
        self.assertEqual(laid((5.,40.)),"tak_jelas")                    # not the spot
        self.assertEqual(laid((5.,35.5),2),"tak_jelas")
        self.assertEqual(laid((5.,35.5),5,wait=4),"tak_jelas")            # play had gone on for a while
        self.assertEqual(laid((5.,35.5),5,pause=(0,0),wait=1),"mental")       # no break: play went on

    def test_beside_the_goal_and_play_stopped(self):
        """30 December 2026, 12:51:18: seen beside the post, then a replay, and the goal kick was not seen."""
        def shot(y,stop,corner=False,goal=False):
            self.r = ShotResults()
            shots = [(10.,"a",12.)]
            for i in range(350):
                t = round(10+i/5,1)
                p = (93.,30.) if i==0 else (104.,y) if i in (5,6) else (60.,20.) if t>40 and i%3 else None
                self.r.observe(t,p,False,shots,1,stop<=t-10<=25)
                if corner and t==30:
                    self.r.corner(t,"a",t)
                if goal and t==30:
                    self.r.scored(10.,"a",shots,t)
            return self.r.results[10.,"a"]
        self.assertEqual(shot(24.,3),"melenceng")
        self.assertEqual(shot(41.,3),"melenceng")
        self.assertEqual(shot(34.,3),"tak_jelas")           # between the posts
        self.assertEqual(shot(24.,9),"tak_jelas")           # play went on first: perhaps he caught it
        self.assertEqual(shot(24.,3,corner=True),"mental")
        self.assertEqual(shot(24.,3,goal=True),"gol")

    def test_a_goal_ends_the_wait_for_a_restart(self):
        shots = [(10.,"a",12.)]
        for i in range(60):
            self.r.observe(10+i/5,None,False,shots,1,i>10)
        self.assertIsNotNone(self.r.pending)
        self.r.scored(20.,"a",[*shots,(20.,"a",9.)],23.)
        self.r.corner(40.,"a",40.)
        self.assertEqual(self.r.results,{(10.,"a"):"tak_jelas",(20.,"a"):"gol"})

    def test_a_goal_on_the_board_beats_the_restart(self):
        self.assertEqual(self.restart([(5.8,43)]*12),"melenceng")
        self.r.scored(10,"a",[(10.,"a",12.)],70)
        self.assertEqual(self.r.results[10.,"a"],"gol")

    def go_on(self,ball,held,stop=None):
        """ball: seconds after the shot, depth, width."""
        self.r = ShotResults()
        for i in range(60):
            p = next((p[1:] for p in ball if round(p[0]*5)==i),None)
            self.r.observe(10+i/5,p,any(round(t*5)==i for t in held),[(10.,"b",12.)],1,stop is not None and i>=stop*5)
        return self.r.results[10.,"b"]

    def test_play_goes_on_after_the_keeper_had_it(self):
        """BRA - MEX, 68:03: Ochoa caught it and threw it out; 30,36 and 35,38 were wrong finds."""
        shot = [(0,9,22),(.2,7,26),(.4,5,30),(.8,6,39)]
        rest = [(1.4,30,36),(2.2,35,38),(4.6,16,32),(7.4,58,3),(7.6,58,3)]
        self.assertEqual(self.go_on(shot+rest,(.8,)),"ditangkap")
        self.assertEqual(self.go_on(shot+rest,()),"tak_jelas")                 # nobody saw it with him
        self.assertEqual(self.go_on(shot+rest,(.8,),stop=9),"tak_jelas")       # perhaps it went out
        self.assertEqual(self.go_on(shot+[(1.8,12,45),(2.,14,47),(3.,24,50),(3.2,25,51)],(.8,)),"ditepis")
        # GHA - ROU, 73:02: a wrong find 50 metres away a second later, and the shot went wide.
        self.assertEqual(self.go_on([(0,10,41),(.4,3,35),(1.8,55,8),(2.,57,11),(2.2,59,14)],(.4,)),"tak_jelas")

    def test_play_that_never_stops_means_somebody_stopped_it(self):
        """LIV - ATA, 31 December 2026: a shot by ZAPATA stayed unclear although play simply went on."""
        def after(stops=(),laid=False,until=30):
            self.r = ShotResults()
            for i in range(until*5):
                ball = (99.5,38.) if laid and i>=60 else (60.,20.) if i%4==0 else None
                self.r.observe(10+i/5,ball,False,[(10.,"a",12.)],1,i in stops)
            return self.r.results[10.,"a"]
        self.assertEqual(after(),"mental")
        self.assertEqual(after(until=20),"tak_jelas")       # too early to tell
        self.assertEqual(after(stops=(70,)),"mental")       # one picture is no break
        self.assertEqual(after(stops=range(70,76)),"tak_jelas")
        self.assertEqual(after(stops=range(5,40)),"tak_jelas")
        self.assertEqual(after(laid=True),"tak_jelas")      # a goal kick taken at once
        after()
        self.assertIsNone(self.r.latest(40.))               # no news by then

    def test_nothing_is_joined_across_a_cut(self):
        ball = [(14,36),(9,35),(4,34),(6.5,36),(9,39),(12,42)]
        self.assertEqual(self.play(ball,held=(2,),stop=3),"tak_jelas")

    def test_each_shot_is_counted_once(self):
        shots = [(10.,"a",12.),(30.,"a",9.),(40.,"b",9.)]
        self.r.results = {(10.,"a"):"gol",(30.,"a"):"ditepis"}
        stats = self.r.stats(50,shots)
        self.assertEqual(result_text(stats,"a"),"1 gol, 1 ditepis kiper")
        self.assertEqual(result_text(stats,"b"),"1 belum jelas")
        self.assertEqual(result_text(self.r.stats(5,shots),"a"),"belum ada tembakan")
        self.assertEqual(sum(n for k,n in stats.items() if "tepat" not in k),3)
        self.assertEqual((stats["tembakan_tepat_a_laga"],stats["tembakan_tepat_b_laga"]),(2,0))


class KeeperTests(unittest.TestCase):
    view = Projection(400,150,-.45,17,88.5,24.84)

    def person(self,depth,across):
        """A row whose feet stand at this place."""
        def miss(q):
            g = self.view.ground(q[0],q[1]+.46*q[3])
            return abs(105-g[0]-depth)+abs(g[1]-across) if g else 9e9
        return min(((x,y,14,34,.9) for x in range(100,640,4) for y in range(80,330,4)),key=miss)

    def test_last_man_in_front_of_goal(self):
        keeper,defender = self.person(3,34),self.person(9,36)
        self.assertEqual(find_keeper(self.view,[defender,keeper]),keeper)
        self.assertIsNone(find_keeper(self.view,[self.person(30,34)]))
        self.assertIsNone(find_keeper(self.view,[]))

    def test_keeper_down_but_not_a_sliding_defender(self):
        def lying(depth,across):
            x,y,_,h,_ = self.person(depth,across)
            return x,y+.46*h-.4*16,24,16,.3
        keeper,defender = self.person(2,34),self.person(9,30)
        self.assertTrue(keeper_down(self.view,[lying(4,33)],[defender]))
        self.assertTrue(keeper_down(self.view,[lying(4,33)],[self.person(4,33)]))   # found twice
        self.assertFalse(keeper_down(self.view,[lying(7,38)],[keeper,defender]))
        self.assertFalse(keeper_down(self.view,[lying(20,34)],[]))
        self.assertFalse(keeper_down(self.view,[],[keeper]))

    def test_pitch_lost_for_a_moment_moves_with_the_camera(self):
        last = LastView()
        self.assertIsNone(last.update(1.,None,(0,0)))
        self.assertIs(last.update(2.,self.view,None),self.view)
        spot = self.view.ground(300,200)
        self.assertEqual(last.update(2.2,None,(-12,3)).ground(288,203),spot)
        self.assertEqual(last.update(2.4,None,(-8,1)).ground(280,204),spot)
        self.assertIsNone(last.update(2.6,None,(0,0)))              # too long ago
        last.update(3.,self.view,None)
        self.assertIsNone(last.update(3.2,None,None))               # a cut
        self.assertIsNone(last.update(3.3,None,(0,0)))

    def test_two_men_on_one_line_are_not_told_apart(self):
        self.assertIsNone(find_keeper(self.view,[self.person(3,31),self.person(3,37)]))

    def test_ball_at_the_body(self):
        row = (300,200,14,34,.9)
        self.assertTrue(at_body((310,190),row))
        self.assertFalse(at_body((340,190),row))
        self.assertFalse(at_body((300,160),row))
        self.assertTrue(beside((340,190),row))
        self.assertFalse(beside((300,230),row))     # rolls on the ground in front of the camera
        self.assertFalse(beside((400,190),row))


class AppTests(unittest.TestCase):
    def test_follows_the_shots_of_the_match(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.direction = 1
        for i,(x,y) in enumerate([(91,41),(94,38),(98,30),(100,26),(103,22),*[(None,None)]*24]):
            p.possession.history.append(NS(time=10+i/6,seen=x is not None,absolute=x,lateral=y))
            if i==1:
                p.shots.done.append((10.,"a",14.))
            p.follow_results(10+i/6,False)
        self.assertEqual(p.results.results[10.,"a"],"melenceng")

    def test_summary_page_after_a_restart(self):
        def row(total,**kinds):
            blank = {f"tembakan_{k}_{q}_laga":"0" for q in "ab"
                     for k in ("gol","ditangkap","ditepis","mental","melenceng","tak_jelas")}
            return {**blank,"tembakan_a_laga":str(total),"tembakan_b_laga":"0",
                    **{f"tembakan_{k}_a_laga":str(v) for k,v in kinds.items()}}
        rows = [row(1,tak_jelas=1),row(2,gol=1,melenceng=1),row(0),row(1,ditepis=1)]
        self.assertEqual(results_seen(rows,"a"),"1 gol, 1 ditepis kiper, 1 melenceng")
        self.assertIsNone(results_seen([{}],"a"))


if __name__ == "__main__":
    unittest.main()
