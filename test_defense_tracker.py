import unittest
from types import SimpleNamespace as NS

import numpy as np

from defense_tracker import DefenseTracker
from dashboard import draw_defense, defense_text


class DefenseTests(unittest.TestCase):
    def setUp(self):
        self.d = DefenseTracker()
        view = NS(ground=lambda x,y:(x,y),column=lambda u,y:5*u)
        body = NS(generation=1,shift=(0,0),pitch=NS(view=view),ball=NS(discontinuity=False))
        self.t = NS(teams=("A","B"),direction=1,body=body,orientation=NS(manual=True))

    def feed(self,t,x,team=1,stop=False,lateral=30,identity=3,passed=False,free=False):
        groups = [[(20,30),(22,44)],[(x,lateral)]]
        if team==0:
            groups = [[(105-u,v) for u,v in g] for g in groups]
        body = self.t.body
        body.ids = dict(zip(groups[0]+groups[1],[1,2,identity]))
        body.sizes = {xy:(4,6) for xy in body.ids}
        self.t.visible = groups if team else groups[::-1]
        sample = NS(seen=True,owner=-1 if free else team,absolute=x if team else 105-x,
                    identity=identity,passed=passed,lateral=lateral)
        self.d.observe(self.t,sample,t,stop)

    def test_confirmed_carrier_without_id(self):
        self.feed(0,22)
        self.feed(.2,18,identity=None)
        self.assertFalse(self.d.events)
        s = NS(seen=True,owner=1,identity=None,absolute=18,lateral=33,foot_offset=(0,.24))
        self.d.observe(self.t,s,.4)
        self.assertEqual(self.d.counts(.4,0),(1,1))

    def test_isolated_keeper_does_not_hide_pair(self):
        self.feed(0,24)
        self.t.visible[0].append((2,34))
        self.t.body.ids[2,34] = 9
        self.t.body.sizes[2,34] = (4,6)
        self.d.observe(self.t,NS(seen=False),.2)
        self.assertEqual(self.d.lines,[(0,100,100)])

    def test_covering_defender(self):
        self.feed(0,24)
        self.t.visible[0].append((9,30))
        self.t.body.ids[9,30] = 9
        self.t.body.sizes[9,30] = (4,6)
        self.d.observe(self.t,NS(seen=False),.2)
        self.assertEqual(self.d.lines,[(0,45,45)])

    def test_uncertain_pass_and_expiry(self):
        self.feed(0,25)
        self.d.observe(self.t,NS(seen=False),.2)
        self.feed(.4,18,identity=4)
        self.assertEqual(self.d.indications(.4,0,"pass"),(1,1))
        self.assertEqual(self.d.counts(.4,0,"pass"),(0,0))
        self.assertEqual(self.d.indications(31,0,"pass"),(0,1))
        self.assertEqual(self.d.indications(61,0,"pass"),(0,0))
        self.assertIn("(+1?)",defense_text(self.d,["A","B"],1))
        self.assertFalse(self.d.events)

    def test_long_gap(self):
        self.feed(0,25)
        self.d.observe(self.t,NS(seen=False),.4)
        self.feed(.8,18,identity=4)
        self.assertFalse(self.d.possible or self.d.passes)

    def test_uncertain_carry(self):
        self.feed(0,22,identity=None)
        s = NS(seen=True,owner=1,identity=None,absolute=22,lateral=33,foot_offset=(0,.24))
        self.d.observe(self.t,s,.1)
        self.feed(.5,18)
        self.assertEqual(self.d.indications(.5,0,"dribble"),(1,1))
        self.assertFalse(self.d.events)

    def test_two_point_shot_then_confirmed(self):
        for team in (0,1):
            t = team*5
            self.feed(t,23,team,lateral=34,free=True)
            self.feed(t+.3,13,team,lateral=34,free=True)
            self.assertEqual(self.d.indications(t+.3,1-team,"shot"),(1,1))
            self.d.follow_shots([(t,"ab"[team],23)],t+.4)
            self.assertEqual(self.d.indications(t+.4,1-team,"shot"),(0,0))
            self.assertEqual(self.d.counts(t+.4,1-team,"shot"),(1,1))

    def test_wide_cross_and_cut(self):
        self.feed(0,23,lateral=8,free=True)
        self.feed(.3,13,lateral=9,free=True)
        self.feed(1,23,lateral=34,free=True)
        self.t.body.ball.discontinuity = True
        self.feed(1.3,13,lateral=34,free=True)
        self.assertFalse(self.d.possible)

    def test_ball_both_directions_without_receiver(self):
        for team in (0,1):
            self.feed(team,24,team,free=True)
            self.feed(team+.3,18,team,free=True)
            self.feed(team+.5,15,team,free=True)
            self.assertEqual(self.d.counts(2,1-team,"ball"),(1,1))
        self.assertEqual(self.d.counts(31,1,"ball"),(None,1))
        self.assertEqual(self.d.counts(31,0,"ball"),(1,1))
        self.assertEqual(self.d.counts(62,0,"ball"),(None,None))
        self.assertFalse(self.d.events or self.d.passes or self.d.shots)

    def test_hold_reprojects_and_marks_uncertain_crossing(self):
        self.feed(0,24,free=True)
        self.t.visible = [[],[]]
        self.t.body.pitch.view.column = lambda u,y:5*u+16
        self.d.observe(self.t,NS(seen=True,absolute=18,owner=-1),.25)
        self.assertEqual(self.d.lines,[(0,116,116)])
        self.assertEqual(self.d.estimated,{0})
        self.assertEqual(self.d.indications(.3,0,"ball"),(1,1))
        self.feed(.4,16,free=True)
        self.assertFalse(self.d.estimated or self.d.crossings)
        self.assertIn("A 0 (+1?) / 0 (+1?)",defense_text(self.d,["A","B"],.5))

    def test_pan_without_map_and_expiration(self):
        self.feed(0,24,free=True)
        self.t.body.pitch.view = None
        self.t.body.shift = (7,3)
        for t,x in ((.2,107),(.6,114)):
            self.d.observe(self.t,NS(seen=False),t)
            self.assertEqual(self.d.lines,[(0,x,x)])
        self.d.observe(self.t,NS(seen=False),.81)
        self.assertFalse(self.d.lines or self.d.crossings)

    def test_ball_jitter_then_real_reentry(self):
        for n,x in enumerate([23,19,20.8,19,23,18]):
            self.feed(.2*n,x,free=True)
        self.assertEqual(self.d.counts(1,0,"ball"),(2,2))

    def test_no_cross_from_line_motion_or_replay(self):
        self.feed(0,24,free=True)
        self.d.crossing(0,1,25,NS(seen=True,absolute=24),.4,False)
        self.feed(.5,24,free=True)
        self.feed(.6,22,stop=True)
        self.assertFalse(self.d.lines)
        self.feed(.8,18,free=True)
        self.assertFalse(self.d.crossings or self.d.possible)

    def test_lost_ball_keeps_line_but_forgets_path(self):
        self.feed(0,24,free=True)
        self.t.visible = ()
        self.t.body.ball.discontinuity = True
        self.d.observe(self.t,NS(seen=True,absolute=18,owner=-1),.2)
        self.assertTrue(self.d.lines)
        self.assertFalse(self.d.crossings or self.d.possible)

    def pending(self,t,x,team,identity):
        self.feed(t,x,team,identity=identity,free=True)
        self.d.observe(self.t,NS(seen=True,owner=-1,pending_team=team,
                               absolute=x if team else 105-x,lateral=33),t+.01)

    def test_pending_then_confirmed_both_teams(self):
        for team in (0,1):
            for identity,kind in ((3,"dribble"),(4,"pass")):
                self.d = DefenseTracker()
                self.feed(0,23,team)
                self.pending(.35,18,team,identity)
                self.assertEqual(self.d.indications(.4,1-team,kind),(1,1))
                self.assertEqual(self.d.counts(.4,1-team,kind),(0,0))
                self.assertEqual(self.d.indications(.4,team,kind),(0,0))
                self.feed(.55,17,team,identity=identity,passed=identity==4)
                self.assertEqual(self.d.indications(.6,1-team,kind),(0,0))
                self.assertEqual(self.d.counts(.6,1-team,kind),(1,1))
                self.assertEqual(self.d.counts(31,1-team,kind),(None,1))
                self.assertEqual(self.d.counts(61,1-team,kind),(None,None))

    def test_anonymous_fast_reception_is_only_possible(self):
        self.feed(0,27)
        self.feed(.3,18,identity=None)
        sample = NS(seen=True,owner=1,identity=None,absolute=18,lateral=33,foot_offset=(0,.24))
        self.d.observe(self.t,sample,.35)
        self.assertEqual(self.d.indications(.4,0,"pass"),(1,1))
        self.assertFalse(self.d.passes or self.d.events)

    def test_unseen_receiver_does_not_imply_pass(self):
        self.feed(0,25)
        self.feed(.3,18,identity=4,free=True)
        self.d.observe(self.t,NS(seen=True,owner=-1,pending_team=1,
                               absolute=18,lateral=55),.35)
        self.assertFalse(self.d.possible)

    def test_shot_sample_exactly_on_line(self):
        for team in (0,1):
            self.d = DefenseTracker()
            for t,x in ((0,26),(.2,20),(.4,14)):
                self.feed(t,x,team,lateral=34,free=True)
            self.assertEqual(self.d.indications(.4,1-team,"shot"),(1,1))
            self.d.follow_shots([(0,"ab"[team],26)],.41)
            self.assertEqual(self.d.indications(.5,1-team,"shot"),(0,0))
            self.assertEqual(self.d.counts(.5,1-team,"shot"),(1,1))

    def test_held_line_shot_is_only_possible_once(self):
        self.feed(0,24,free=True,lateral=34)
        self.t.visible = ()
        self.d.observe(self.t,NS(seen=True,owner=-1,absolute=14,lateral=34),.4)
        for t in (.4,.5,2.2):
            self.d.follow_shots([(0,"b",24)],t)
        self.assertEqual(self.d.indications(3,0,"shot"),(1,1))
        self.assertEqual(self.d.indications(31,0,"shot"),(0,1))
        self.assertFalse(self.d.shots)

    def test_pair_and_expiry(self):
        self.feed(0,24)
        self.feed(.3,18)
        self.feed(.5,24)
        self.feed(.8,18)
        self.assertEqual(self.d.counts(1,0),(1,1))
        self.assertEqual(self.d.counts(1,1),(None,None))
        self.assertEqual(self.d.counts(31,0),(None,1))
        self.assertEqual(self.d.counts(61,0),(None,None))
        self.assertIn("A 1 / 1",defense_text(self.d,["A","B"],1))

    def test_pass_other_direction_two_defenders(self):
        self.feed(0,24,0,lateral=37)
        self.feed(.4,18,0,lateral=37,identity=4,passed=True)
        self.assertEqual(self.d.counts(1,1),(0,0))
        self.assertEqual(self.d.counts(1,1,"pass"),(1,1))
        self.assertFalse(self.d.marks)
        self.assertEqual(self.d.counts(30.4,1,"pass"),(None,1))
        self.assertEqual(self.d.counts(60.4,1,"pass"),(None,None))

    def test_dribble_other_direction_two_defenders(self):
        self.feed(0,24,0,lateral=37)
        self.feed(.4,18,0,lateral=37)
        self.assertEqual(self.d.counts(1,1),(2,2))
        self.assertEqual(len(self.d.marks),2)
        frame = np.zeros((360,640,3),np.uint8)
        draw_defense(frame,self.d,.5)
        self.assertTrue(frame[:,425].any())
        self.assertTrue((frame[:,:,0]==255).any())
        frame.fill(0)
        draw_defense(frame,self.d,2)
        self.assertFalse(frame.any())

    def test_pass_must_reach_beyond_deepest_defender(self):
        self.feed(0,26)
        self.feed(.4,21,identity=4,passed=True)
        self.assertFalse(self.d.passes)
        self.feed(.7,17,identity=5,passed=True)
        self.assertEqual(self.d.counts(1,0,"pass"),(1,1))
        self.assertFalse(self.d.events)

    def test_shot_through_line_both_sides(self):
        from shot_tracker import ShotTracker
        for team in (0,1):
            shot = ShotTracker()
            for j,x in enumerate((23,18,13)):
                t = .2*j+team*5
                self.feed(t,x,team,free=True)
                shot.observe(t,(x if team else 105-x,34),None,1)
                self.d.follow_shots(shot.done,t)
            self.d.follow_shots(shot.done,t+.1)
            self.assertEqual(self.d.counts(t+.1,1-team,"shot"),(1,1))
        self.assertFalse(self.d.events or self.d.passes)
        self.assertEqual(self.d.counts(31,1,"shot"),(None,1))
        self.assertEqual(self.d.counts(61,1,"shot"),(None,None))
        self.assertEqual(len(defense_text(self.d,iter(("A","B")),6).splitlines()),4)

    def test_shot_inside_line_and_cut_are_not_crossings(self):
        self.feed(0,17,free=True)
        self.feed(.2,12,free=True)
        self.d.follow_shots([(0,"b",17)],.2)
        self.feed(1,24,free=True)
        self.feed(1.1,20,stop=True)
        self.feed(1.4,14,free=True)
        self.d.follow_shots([(1,"b",24)],1.4)
        self.assertFalse(self.d.shots)

    def test_break_or_missing_identity(self):
        self.feed(0,24)
        self.feed(.1,23,stop=True)
        self.feed(.3,18)
        self.assertEqual(self.d.counts(.3,0),(0,0))
        self.feed(.5,24)
        self.feed(.8,18,identity=None)
        self.assertFalse(self.d.events)

    def test_wrong_flank_and_camera_cut(self):
        self.feed(0,24)
        self.feed(.3,18,lateral=12)
        self.t.body.generation += 1
        self.feed(.5,18)
        self.assertFalse(self.d.events)
