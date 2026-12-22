import unittest
from types import SimpleNamespace as NS

from match_patterns import MatchPatterns


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.entries = MatchPatterns().entries
        self.ball = NS(measured=True,method="Deteksi",discontinuity=False)
        pitch = NS(view=NS(ground=lambda x,y:(x,y)))
        self.tracker = NS(teams=("A","B"),direction=1,orientation=NS(manual=True),
                          body=NS(ball=self.ball,pitch=pitch,shift=(0,0)))

    def feed(self,t,x,y=34,paused=False):
        self.ball.point = x,y
        self.entries.observe(self.tracker,t,paused)

    def test_same_shot_hidden_then_seen_inside(self):
        self.feed(0,85)
        self.feed(.2,91)
        self.feed(.7,85)
        self.feed(1.,94)
        self.ball.measured = False
        self.feed(1.5,80)
        self.ball.measured = True
        self.feed(1.8,97)
        self.assertEqual(len(self.entries.events),1)
        self.feed(2,85)
        self.feed(2.25,92)
        self.assertEqual(len(self.entries.events),2)

    def test_shallow_false_exit_after_shot(self):
        for n,x in enumerate((85,91,93,87.6,90)):
            self.feed(.2*n,x)
        self.assertEqual(len(self.entries.events),1)
        self.feed(.9,87.6)
        self.feed(1.1,87.4)
        self.feed(1.3,90)
        self.assertEqual(len(self.entries.events),2)

    def test_windows_and_reentry(self):
        for t,x in enumerate((90,87,90,91,88.4,89,87,90)):
            self.feed(t*.25,x)
        self.feed(40,18)
        self.feed(40.25,15)
        stats = self.entries.stats(41)
        self.assertEqual(stats["bola_masuk_a_60s"],2)
        self.assertEqual(stats["bola_masuk_b_30s"],1)
        self.assertEqual(stats["bola_masuk_total_30s"],1)
        self.assertEqual(stats["bola_masuk_total_60s"],3)
        self.assertEqual(self.entries.stats(1)["bola_masuk_total_laga"],1)
        self.assertEqual(self.entries.stats(101)["bola_masuk_total_laga"],3)
        self.assertEqual(self.entries.stats(101)["bola_masuk_total_60s"],0)

    def test_no_link_across_break(self):
        self.feed(1,87)
        self.feed(1.2,89,paused=True)
        self.feed(1.4,90)
        self.feed(2,87)
        self.ball.measured = False
        self.feed(2.2,90)
        self.ball.measured = True
        self.feed(3,90)
        self.feed(4,87)
        self.tracker.direction = -1
        self.feed(4.2,90)
        self.assertFalse(self.entries.events)

    def test_entry_waits_for_the_attacking_direction(self):
        self.tracker.orientation = NS(manual=False,confirmed=False,conflict=False)
        self.feed(1,87)
        self.feed(1.2,90)
        self.assertEqual((self.entries.events,self.entries.waiting),([],[(1.2,1)]))
        self.tracker.direction = -1
        self.tracker.orientation.confirmed = True
        self.feed(2,60)
        self.assertEqual((self.entries.events,self.entries.waiting),([(1.2,"b")],[]))

    def play(self,before,after=()):
        """One entry at 3.2 s into B's box, with teams seen on the ball."""
        for t,team in before:
            self.entries.note_touch(t,team)
        self.feed(3,87)
        self.feed(3.2,90)
        for t,team in after:
            self.entries.note_touch(t,team)
        self.assertEqual(self.entries.events,[(3.2,"a")])
        return self.entries.origin(3.2,"a",9)

    def test_back_pass_is_own_possession(self):
        self.assertEqual(self.play([(1,1),(2,1),(2.8,1)],[(3.8,1)]),"sendiri")
        stats = self.entries.stats(9)
        self.assertEqual((stats["bola_masuk_sendiri_b_30s"],stats["bola_masuk_serangan_a_30s"],
                          stats["bola_masuk_a_30s"]),(1,0,1))
        self.assertEqual(self.entries.count("serangan",30,9),(0,0))

    def test_attack_and_intercepted_back_pass(self):
        self.assertEqual(self.play([(1,1),(2.8,0)],[(3.8,1)]),"serangan")
        self.setUp()
        self.assertEqual(self.play([(1,1),(2.8,1)],[(3.8,0)]),"serangan")

    def test_weak_evidence_stays_unknown(self):
        self.assertEqual(self.play([]),"tak_pasti")
        self.setUp()
        self.assertEqual(self.play([(2.8,1)],[(3.8,1)]),"tak_pasti")
        self.setUp()
        self.play([(1,1),(2.8,1)])
        self.assertEqual(self.entries.origin(3.2,"a",4),"tak_pasti")
        self.assertEqual(self.entries.origin(3.2,"a",6),"sendiri")

    def test_cut_forgets_who_had_the_ball(self):
        self.entries.note_touch(1,1)
        self.entries.note_touch(2,1)
        self.feed(2.5,87,paused=True)
        self.assertEqual(self.play([]),"tak_pasti")

    def test_flank_after_swap(self):
        self.tracker.direction = -1
        self.feed(1,94,55)
        self.feed(1.2,94,52)
        self.assertEqual(self.entries.events,[(1.2,"b")])

    def flight(self,side,positions,pause=None):
        import numpy as np
        from pitch_mapper import PenaltyOutline
        corners = np.float32([[88.5,13.84],[105,13.84],[105,54.16],[88.5,54.16]])
        if side<0:
            corners[:,0] = 105-corners[:,0]
        self.tracker.body.pitch.outline = PenaltyOutline(side,corners,0)
        self.ball.measured = False
        for i,x in enumerate(positions):
            self.ball.airborne = [(x if side<0 else 105-x,29,i==0)]
            self.entries.observe(self.tracker,i*.25,paused=i==pause)

    def test_fast_shot_both_sides(self):
        for side,key in ((-1,"b"),(1,"a")):
            self.entries = MatchPatterns().entries
            self.flight(side,[22,15,10,5])
            self.assertEqual(self.entries.events,[(.5,key)])

    def test_no_flight_from_pause_or_stationary_mark(self):
        self.flight(1,[22,15,10],pause=1)
        self.flight(1,[22,15,15])
        self.assertFalse(self.entries.events)

    def test_minimum_is_not_an_individual_event(self):
        boxes = MatchPatterns().boxes
        boxes.history.append((1,[3,None],[1,None],[0,None]))
        stats = boxes.stats(30,1)
        self.assertEqual(stats["minimal_tanpa_bola_a"],2)
        self.assertEqual(stats["minimal_tanpa_bola_b"],"")
        self.assertEqual(stats["masuk_tanpa_bola_a"],0)

    def test_alternate_highlights_across_front_and_flank(self):
        import numpy as np
        from pitch_mapper import PenaltyOutline
        corners = np.float32([[260,90],[490,90],[490,280],[260,280]])
        self.tracker.body.pitch.outline = PenaltyOutline(1,corners,0)
        for i,(x,y) in enumerate([(190,135),(275,140),(360,146),
                                  (350,65),(360,115),(370,160)]):
            self.ball.airborne = [(x,y,False),(480,173,False)]
            self.feed(i*.2+(1 if i>=3 else 0),120,220)
        self.assertEqual([key for _,key in self.entries.events],["a","a"])

    def test_dark_player_panel(self):
        import numpy as np
        from ball_tracker import player_panel
        frame = np.full((360,640,3),135,np.uint8)
        self.assertFalse(player_panel(frame,532,313))
        frame[309:319,478:585] = 35
        frame[312:315,531:534] = 240
        self.assertTrue(player_panel(frame,532,313))
        self.assertFalse(player_panel(frame,532,220))


class HiddenCrossingTests(unittest.TestCase):
    """The ball is covered by a player while it crosses the line."""
    def entries(self,path,**late):
        from ball_tracker import BallEntries
        entries = BallEntries()
        found = []
        for now,point in path:
            local = late.get("local",True)
            if entries.reappeared(now,point,1,local,late.get("source",{}).get(now,"x")):
                found.append(now)
                entries.record(now,"a",1,entries.far[1],point)
        return found

    def test_seen_outside_then_twice_inside(self):
        self.assertEqual(self.entries([(0,(82,34)),(1.6,(93,33)),(1.8,(94,33)),(2.0,(95,33))]),[1.8])

    def test_one_sighting_or_a_long_gap_is_not_enough(self):
        self.assertEqual(self.entries([(0,(82,34)),(1.6,(93,33))]),[])
        self.assertEqual(self.entries([(0,(82,34)),(4.,(93,33)),(4.2,(94,33))]),[])

    def test_impossible_jump_and_changed_teams(self):
        self.assertEqual(self.entries([(0,(40,34)),(.4,(93,33)),(.6,(94,33))]),[])
        self.assertEqual(self.entries([(0,(82,34)),(1.6,(93,33)),(1.8,(94,33))],source={0:"lama"}),[])

    def test_inside_needs_the_box_lines(self):
        self.assertEqual(self.entries([(0,(82,34)),(1.6,(93,33)),(1.8,(94,33))],local=False),[])


if __name__ == "__main__":
    unittest.main()
