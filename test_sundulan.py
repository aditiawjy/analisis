import unittest
from types import SimpleNamespace as NS

from defense_tracker import AttackTracker, attack_text
from header_tracker import HeaderTracker, at_goal
from match_patterns import MatchPatterns
from shot_tracker import ShotTracker

STEP = 1/6
# A player 30 px high standing at (300,200): head near y 187, feet near y 214.
MAN = (0,300.,200.,30.)
IN = [(240,170),(260,176),(280,182)]
OUT = [(280,170),(255,160),(230,150)]


class HeaderTests(unittest.TestCase):
    def setUp(self):
        self.h = HeaderTracker()

    def feed(self,balls,players=(MAN,),shift=(0,0),t=10.):
        found = []
        for i,ball in enumerate(balls):
            moved = [(k,x+shift[0]*i,y+shift[1]*i,h) for k,x,y,h in players]
            point = ball and (ball[0]+shift[0]*i,ball[1]+shift[1]*i)
            result = self.h.observe(t+i*STEP,point,shift if i else (0,0),moved)
            if result:
                found.append(result)
        return found

    def test_ball_turning_at_a_head(self):
        found = self.feed(IN+[None]+OUT)
        self.assertEqual([f[1] for f in found],[0])
        self.assertAlmostEqual(found[0][0],10.45,delta=.2)

    def test_same_header_with_a_moving_camera(self):
        self.assertEqual(len(self.feed(IN+[None]+OUT,shift=(9,-4))),1)

    def test_ball_rolling_behind_the_player(self):
        path = [(240+20*i,187) for i in range(8)]
        self.assertEqual(self.feed(path),[])

    def test_kick_by_a_player_whose_foot_is_there(self):
        kicker = (1,302.,172.,30.)
        self.assertEqual(self.feed(IN+[None]+OUT,(MAN,kicker)),[])

    def test_a_jump_takes_the_ball_above_the_head(self):
        """30 and 31 December 2026: every second header was lost because the ball turned over the head, not at it."""
        higher = lambda by:[p and (p[0],p[1]-by) for p in IN+[None]+OUT]
        self.assertEqual([f[1] for f in self.feed(higher(16))],[0])
        self.setUp()
        self.assertEqual(self.feed(higher(40)),[])                          # far over him
        self.setUp()
        self.assertEqual(self.feed(higher(16),(MAN,(1,302.,142.,30.))),[])  # a foot of somebody behind him
        self.setUp()
        self.assertEqual(self.feed(higher(-16)),[])                         # at his chest or knee

    def test_the_ball_goes_on_slowly_or_is_lost_for_a_moment(self):
        """30 and 31 December 2026: these follow a long ball as often as the clear headers."""
        flat = [(292-6*i,181) for i in range(3)]
        self.assertEqual(len(self.feed(IN+[None]+flat)),1)
        self.setUp()
        self.assertEqual(self.feed(IN+[None]+flat,(MAN,(1,300.,165.,30.))),[])      # a foot not far away: brought down
        self.setUp()
        lost = [IN[0],None,None,None,IN[2],None,OUT[0],OUT[1]]
        lost[0] = (200,158)
        self.assertEqual(len(self.feed(lost)),1)
        self.setUp()
        lost[0:1] = [(160,146),None,None]           # a whole second
        self.assertEqual(self.feed(lost),[])

    def test_a_small_turn_is_no_header(self):
        """LIV - INT, 31 December 2026, checked on video: the ball flew on past everybody."""
        for dx,dy,counted in ((20,-10,0),(20,-20,1)):                   # 43 and 62 degrees
            self.setUp()
            after = [(300+dx*(i+1),186+dy*(i+1)) for i in range(3)]
            self.assertEqual(len(self.feed(IN+[None]+after)),counted,(dx,dy))

    def test_a_pass_at_first_touch_is_no_header(self):
        """LIV - INT, 31 December 2026, checked on video: the ball was at a foot of the same player at once."""
        down = [(296-4*i,206+20*i) for i in range(3)]
        self.assertEqual(self.feed(IN+[None]+down),[])

    def test_a_soft_header_goes_up_and_a_ball_off_the_chest_goes_down(self):
        """MUN - RMA, 67:20 and 74:33."""
        for rise,counted in ((-1,1),(1,0)):
            self.setUp()
            start = 170 if rise<0 else 188
            after = [(292+2*i,start+rise*9*i) for i in range(3)]
            self.assertEqual(len(self.feed(IN+[None]+after)),counted)

    def test_ball_brought_under_control(self):
        self.assertEqual(self.feed(IN+[None,(298,188),(297,190),(296,192)]),[])

    def test_kick_at_the_feet(self):
        low = lambda path:[p and (p[0],p[1]+27) for p in path]
        self.assertEqual(self.feed(low(IN+[None]+OUT)),[])

    def test_duel_has_no_team(self):
        found = self.feed(IN+[None]+OUT,(MAN,(1,303.,201.,30.)))
        self.assertEqual([f[1] for f in found],[None])

    def test_break_between_the_two_paths(self):
        for i,p in enumerate(IN):
            self.h.observe(10+i*STEP,p,(0,0),[MAN])
        self.h.observe(10.5,None,None,[MAN])
        for i,p in enumerate(OUT):
            self.assertIsNone(self.h.observe(10.7+i*STEP,p,(0,0),[MAN]))

    def test_stats_and_text(self):
        self.h.done = [(10,0),(70,0),(75,1),(76,None)]
        s = self.h.stats(80)
        self.assertEqual([s[f"sundulan_a_{w}"] for w in ("30s","60s","laga")],[1,1,2])
        self.assertEqual((s["sundulan_b_laga"],s["sundulan_duel_laga"]),(1,1))
        text = attack_text({**AttackTracker().stats(80),**s},("Putih","Biru")).split("\n")
        self.assertTrue(text[0].endswith("2 sundulan"))
        self.assertTrue(text[1].endswith("1 sundulan  ·  1 duel udara"))


class HeadedShotTests(unittest.TestCase):
    ground = staticmethod(lambda x,y:(x,y))

    def test_direction_of_the_header(self):
        path = lambda *p:[(1,*p[0]),(1.2,*p[1])]
        side,distance = at_goal(self.ground,path((97,30),(100,31)),(95,36))
        self.assertEqual((side,round(distance)),(1,10))
        self.assertIsNone(at_goal(self.ground,path((97,30),(94,31)),(95,36)))      # cleared
        self.assertIsNone(at_goal(self.ground,path((97,30),(98,34)),(95,36)))      # across the box
        self.assertIsNone(at_goal(self.ground,path((72,30),(75,30)),(70,34)))      # midfield
        self.assertIsNone(at_goal(lambda x,y:None,path((97,30),(100,31)),(95,36)))

    def patterns(self,ball=(97,30)):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.body = NS(pitch=NS(view=NS(ground=self.ground)))
        return p,[(5,*ball),(5.2,ball[0]+3,ball[1]+1)]

    def test_attacker_counts_and_defender_does_not(self):
        for team,expected in ((0,[(5,"a")]),(None,[(5,"a")]),(1,[])):
            p,path = self.patterns()
            p.head_shot((5,team,path,(95,36)))
            self.assertEqual([s[:2] for s in p.shots.done],expected)
        p.head_shot(None)

    def test_not_counted_twice(self):
        s = ShotTracker()
        s.add(5,1,9.,1)
        s.add(6,1,9.,1)
        s.add(12,1,9.,None)
        self.assertEqual((len(s.done),len(s.waiting)),(1,1))

    def test_header_is_a_touch(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.find_header = lambda now,stop:(now-.4,1,[],())
        p.head_shot = lambda header:None
        seen = []
        p.entries.observe = lambda tracker,now,pause,changed,touch:seen.append(touch)
        p.tracker.observe = lambda rgb,now:None
        p.observe(None,10.)
        self.assertEqual(seen,[1])


if __name__ == "__main__":
    unittest.main()
