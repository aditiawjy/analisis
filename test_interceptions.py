import unittest
from unittest.mock import patch

import numpy as np

from interceptions import Interceptions
from match_patterns import MatchPatterns, SceneFilter


def play(rows,shots=(),until=20.):
    """rows: time, touching team or None, ball, men (team, x, y); None as a row is a pause."""
    r = Interceptions()
    now = 0.
    for row in rows:
        if row is None:
            r.observe(now,None,None,(),shots=shots,stop=True)
            continue
        now,touch,ball,men = row
        r.observe(now,touch,ball,[m for m in men if m[0] is not None],[m[1:] for m in men],shots)
    while now<until:
        now += .25
        r.observe(now,None,None,(),shots=shots)
    return r.stats(until)


def passing(winner=1,length=16.,free=5.,keep=5,took=2,seconds=1.,gap=.25):
    """Team 1-winner keeps the ball, plays it on, and the other team gets it."""
    giver,rows = 1-winner,[(i*.25,1-winner,(40.,30.),[(1-winner,40.,30.5),(winner,46.,30.)]) for i in range(keep)]
    left = rows[-1][0]
    for i in (1,2,3):
        x = 40+length*i/4
        rows.append((left+seconds*i/4,None,(x,30.),[(giver,40.,30.5),(winner,x+free,30.)]))
    rows += [(left+seconds+i*gap,winner,(40+length,30.),[(winner,40+length,30.5)]) for i in range(took)]
    return rows


class InterceptionTests(unittest.TestCase):
    def test_a_pass_that_the_rival_gets_counts_for_the_rival(self):
        self.assertEqual(play(passing(1)),{"potong_operan_a_laga":0,"potong_operan_b_laga":1})
        self.assertEqual(play(passing(0)),{"potong_operan_a_laga":1,"potong_operan_b_laga":0})

    def test_it_counts_once_however_long_the_rival_keeps_it(self):
        self.assertEqual(play(passing(took=12))["potong_operan_b_laga"],1)

    def test_a_mark_taken_for_the_ball_is_no_interception(self):
        """MUN - RMA, 70:18: a moment later the ball was seen 35 metres away."""
        rows = passing()
        last = rows[-1][0]
        for places,counted in ((((20.,5.),(21.,5.)),0),(((20.,5.),(57.,30.)),1),(((58.,30.),(60.,30.)),1)):
            after = [(last+.3*(i+1),None,place,[(0,40.,30.5)]) for i,place in enumerate(places)]
            self.assertEqual(play(rows+after)["potong_operan_b_laga"],counted)

    def test_a_race_beside_the_ball_is_no_interception(self):
        """MUN - RMA, 70:22: the winner ran along with it for two seconds."""
        for beside,counted in ((3.,0),(6.,1)):
            cut = Interceptions()
            for i in range(9):
                cut.observe(i/10,0,(40.,30.),[(0,40.,30.5),(1,40.+beside,30.)])
            for i in range(9,24):
                x = 40.+(i-8)*.8
                cut.observe(i/10,None,(x,30.),[(0,35.,30.5),(1,x+beside,30.)])
            for i in (24,25):
                cut.observe(i/10,1,(52.8,30.),[(0,35.,30.5),(1,52.8,30.5)])
            cut.settle(9.,())
            self.assertEqual(len(cut.done),counted)

    def test_the_rival_who_steps_in_front_of_the_receiver_cut_it_off(self):
        rows = passing(length=18.,seconds=1.2,took=3,gap=.3)
        for i,counted in ((-4,1),(-5,0)):           # .3 seconds before the end, and .6
            now,touch,ball,men = rows[i]
            seen = list(rows)
            seen[i] = now,touch,ball,men+[(0,ball[0]+1,ball[1])]
            seen[-3:] = [(t,k,b,m+[(0,b[0]+1.5,b[1])]) for t,k,b,m in seen[-3:]]
            self.assertEqual(play(seen)["potong_operan_b_laga"],counted)

    def lose(self,rows,shots=()):
        r = Interceptions()
        for now,touch,ball,men in rows:
            r.observe(now,touch,ball,men,[m[1:] for m in men],shots)
        r.observe(30.,None,None,(),shots=shots)
        return tuple(r.losses(30.).values()),r

    def test_every_ball_lost_counts_once(self):
        tackle = [(t,k,b,men+[(0,b[0]-2,b[1])] if k==1 else men) for t,k,b,men in passing(length=3.,took=6)]      # the one robbed stands by
        lost,r = self.lose(tackle)
        self.assertEqual((lost,r.stats(30.)["potong_operan_b_laga"]),((1,0),0))
        self.assertEqual([(team,round(length),why) for _,team,length,_,why in r.log],[(0,3,"terlalu dekat")])
        self.assertEqual(self.lose(passing(took=6))[0],(1,0))           # an interception is one ball lost, not two
        self.assertEqual(self.lose(passing(took=2))[0],(1,0))           # also when the rival had it only briefly
        self.assertEqual(self.lose(passing(0,took=6))[0],(0,1))
        unknown = [(t,k,None,()) for t,k,_,_ in tackle]                 # nobody's place is known
        self.assertEqual(self.lose(unknown)[0],(1,0))

    def test_what_is_no_ball_lost(self):
        self.assertEqual(self.lose(passing(length=3.,took=2))[0],(0,0))                     # one moment is not enough
        rows = passing(length=3.,took=6)
        self.assertEqual(self.lose(rows,[(rows[4][0]+.1,"a",20.)])[0],(0,0))                # a shot
        same = [(i*.25,int(i>=5),(40.,30.),[(int(i>=5),40.,30.5)]) for i in range(10)]
        self.assertEqual(self.lose(same)[0],(0,0))                                          # one man, his shirt read wrongly
        late = [(t+(8 if k==1 else 0),k,b,m) for t,k,b,m in rows]
        self.assertEqual(self.lose(late)[0],(0,0))

    def test_a_ball_past_the_goal_mouth_is_no_interception(self):
        """ARS - RMA, 62:58: a cross, stopped by the keeper and cleared by SAKA."""
        rows = passing(length=18.)
        for shift,counted in ((0.,1),(-46.,0)):         # in midfield, and along the own goal line
            moved = [(t,k,(b[0],b[1]) if not shift else (3.,b[0]-20.),[(i,x,y) if not shift else (i,3.+y-30,x-20.) for i,x,y in men])
                     for t,k,b,men in rows]
            if shift:           # taken well beside the goal
                moved[-2:] = [(t,k,(12.,b[1]+12.),[(i,12.,b[1]+12.5) for i,_,_ in men]) for t,k,b,men in moved[-2:]]
            self.assertEqual(play(moved)["potong_operan_b_laga"],counted)

    def test_the_ball_still_at_an_unknown_mans_feet_is_no_pass(self):
        """MEX - SCO, 78:47: SANCHEZ dribbled on and was tackled."""
        rows = passing(length=14.,seconds=1.8)
        now,touch,ball,men = rows[-5]           # .45 seconds after the last touch
        for beside,counted in ((1.5,0),(3.,1)):
            seen = [*rows[:-5],(now,None,(43.,30.),[(None,43.-beside,30.),(1,48.,30.)]),*rows[-4:]]
            self.assertEqual(play(seen)["potong_operan_b_laga"],counted)

    def test_a_short_jump_nobody_saw_is_no_interception(self):
        """SWE - GER, 80:07: KIMMICH had it all along; a boot of FORSBERG was taken for the ball."""
        rows = passing(length=8.,seconds=.6)
        self.assertEqual(play(rows)["potong_operan_b_laga"],1)
        unseen = [r for r in rows if r[1] is not None]
        self.assertEqual(play(unseen)["potong_operan_b_laga"],1)            # he clearly had it until then
        self.assertEqual(play([r for r in unseen if r[0] not in (.5,.75)])["potong_operan_b_laga"],0)

    def test_a_tackle_is_no_interception(self):
        self.assertEqual(play(passing(free=.8,seconds=2.5))["potong_operan_b_laga"],0)      # the rival was beside it
        self.assertEqual(play(passing(length=4.))["potong_operan_b_laga"],0)        # it hardly moved

    def test_a_dribbler_who_is_tackled_does_not_count(self):
        rows = passing(length=14.,seconds=2.)
        # Half a second later it is still at his feet, then out of sight until the rival has it.
        now,touch,ball,men = rows[-5]
        for more,counted in (([(0,ball[0]-1.5,ball[1])],0),([(None,ball[0]-1.5,ball[1])],0),([],1)):
            seen = [*rows[:-5],(now,None,ball,men+more),*rows[-2:]]     # None: his shirt is not recognised
            self.assertEqual(play(seen)["potong_operan_b_laga"],counted)

    def test_a_ball_faster_than_any_runner_was_played(self):
        for length,seconds,counted in ((18.,1.5,1),(10.,1.5,0)):
            rows = [(t,k,b,men if k is not None else ()) for t,k,b,men in passing(length=length,seconds=seconds)]
            self.assertEqual(play(rows)["potong_operan_b_laga"],counted)     # nobody's place is known meanwhile

    def test_a_long_ball_may_take_longer(self):
        self.assertEqual(play(passing(length=38.,seconds=4.))["potong_operan_b_laga"],1)
        self.assertEqual(play(passing(length=14.,seconds=4.))["potong_operan_b_laga"],0)

    def test_with_somebody_near_a_third_touch_must_show_who_has_it(self):
        for took,counted in ((2,0),(3,1),(9,1)):
            rows = [(t,k,b,men+[(None,b[0],b[1]+3)] if k==1 else men) for t,k,b,men in passing(took=took)]
            self.assertEqual(play(rows)["potong_operan_b_laga"],counted)

    def test_a_team_that_simply_plays_on_never_lost_the_ball(self):
        """AUS-QAT, 36:08: for three pictures a yellow boot was taken for the ball."""
        for again,counted in ((1,1),(6,0)):
            rows = passing(took=3)
            last = rows[-1][0]
            rows += [(last+.25*(i+1),0,(44.,30.),[(0,44.,30.5)]) for i in range(again)]
            self.assertEqual(play(rows)["potong_operan_b_laga"],counted)
        kept = passing(took=5)                                  # the rival has it for a while and loses it again
        kept += [(kept[-1][0]+.25*(i+1),0,(56.,30.),[(0,56.,30.5)]) for i in range(6)]
        self.assertEqual(play(kept)["potong_operan_b_laga"],1)

    def test_the_same_man_in_another_shirt_is_no_pass_of_the_rival(self):
        # Team 1 had the ball; its man is read as team 0 for a while and passes to a team-mate.
        before = [(i*.25,1,(38.,30.),[(1,38.,30.5)]) for i in range(4)]
        after = [(t+1.,k,b,[m for m in men if k is None or m[0]==k]) for t,k,b,men in passing()]
        self.assertEqual(play(before+after)["potong_operan_b_laga"],0)
        robbed = [(t+1.,k,b,men) for t,k,b,men in passing()]       # a rival robbed of the ball is still near
        robbed = [(t,k,b,men+[(1,b[0]+4,b[1])] if k==0 else men) for t,k,b,men in robbed]
        self.assertEqual(play(before+robbed)["potong_operan_b_laga"],1)

    def test_a_picture_that_the_video_repeats_is_no_evidence(self):
        """Seen live: the video stalled on one picture in which a shirt was read wrongly."""
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        dice = np.random.default_rng(1)
        first,second = (np.dstack([dice.integers(0,40,(360,640)),dice.integers(90,200,(360,640)),dice.integers(0,40,(360,640))]).astype(np.uint8)
                        for _ in range(2))
        judges = [patch.object(p,name) for name in ("follow_shots","follow_results","follow_plates","follow_mistakes")]
        with patch.object(p.corners,"observe") as corners,patch.object(p.form,"observe") as form:
            judged = [judge.start() for judge in judges]
            self.addCleanup(patch.stopall)
            for now,picture in enumerate((first,first,first,second,second)):
                pause = p.scene.observe(picture,now*.3,0.,1.)
                self.assertEqual(pause,"")
                p.observe(picture,now*.3,0,pause,paced=True)
        self.assertEqual([judge.call_count for judge in judged],[2]*4)
        self.assertEqual([call.kwargs for call in corners.call_args_list],[dict(again=True)]*3)
        self.assertEqual([(call.args[1],*call.args[-4:-1]) for call in form.call_args_list],[((None,None),False,False,True)]*3)
        self.assertEqual([round(dt,1) for _,dt,_ in p.samples][1:3],[0.,0.])       # no time on the ball either
        self.assertEqual(p.last,1.2)

    def test_a_repeated_picture_is_recognised(self):
        scene = SceneFilter()
        first = np.random.default_rng(1).integers(0,255,(360,640,3),dtype=np.uint8)
        seen = []
        for now,picture in enumerate((first,first,first[:,::-1],first[:,::-1])):
            scene.observe(picture,now*.3,0.,1.)
            seen.append(scene.repeated(now*.3))
        self.assertEqual(seen,[False,True,False,True])
        self.assertFalse(SceneFilter().repeated(1.))

    def test_a_short_pass_must_be_quick(self):
        self.assertEqual(play(passing(length=8.,seconds=.5))["potong_operan_b_laga"],1)
        self.assertEqual(play(passing(length=8.,seconds=2.))["potong_operan_b_laga"],0)

    def test_an_impossible_jump_does_not_count(self):
        self.assertEqual(play(passing(length=40.,seconds=.5))["potong_operan_b_laga"],0)

    def test_a_shirt_read_wrongly_for_a_moment_does_not_count(self):
        self.assertEqual(play(passing(keep=2))["potong_operan_b_laga"],0)
        self.assertEqual(play(passing(took=1))["potong_operan_b_laga"],0)
        self.assertEqual(play(passing(gap=5.))["potong_operan_b_laga"],0)

    def test_a_pass_that_arrived_first_does_not_count(self):
        rows = passing(length=18.,seconds=2.)
        now,touch,ball,men = rows[-3]
        rows[-3] = now,touch,ball,men+[(0,ball[0]+1,ball[1])]
        self.assertEqual(play(rows)["potong_operan_b_laga"],0)

    def test_a_shot_that_was_stopped_is_no_pass(self):
        left = passing()[4][0]
        self.assertEqual(play(passing(),[(left+.1,"a",20.)])["potong_operan_b_laga"],0)
        self.assertEqual(play(passing(),[(left+.1,"b",20.)])["potong_operan_b_laga"],1)
        near_goal = [(t,k,(b[0]+46,b[1]),[(i,x+46,y) for i,x,y in men]) for t,k,b,men in passing()]
        self.assertEqual(play(near_goal)["potong_operan_b_laga"],0)

    def test_nothing_is_joined_across_a_pause(self):
        rows = passing()
        self.assertEqual(play(rows[:-2]+[None]+rows[-2:])["potong_operan_b_laga"],0)
        self.assertEqual(play(rows+[None])["potong_operan_b_laga"],1)       # settled before the pause

    def test_two_soon_after_each_other_both_count(self):
        first = passing(1,gap=.25,took=5)
        later = [(t+first[-1][0]+.25,k,b,men) for t,k,b,men in passing(0,keep=4)]
        self.assertEqual(play(first+later),{"potong_operan_a_laga":1,"potong_operan_b_laga":1})


if __name__=="__main__":
    unittest.main()
