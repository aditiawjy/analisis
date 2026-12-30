import json
import unittest

from free_kicks import FreeKicks, free_kick_text
from goal_pattern import GoalStory, story_text
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from weak_spots import KICK, WeakSpots, goal_near, signal_text

NAMES = {"a":"LIV","b":"ASM"}


def lay(free,start=0.,spot=(86.,48.),away=10.,lies=1.2,taker=2.,wall=9.,way=1,play=0.,story=None):
    """A break, then the ball lies at `spot`, seen from the side that attacks to the right. Returns when it was last there."""
    turn = lambda x,y:(x,y) if way==1 else (105-x,68-y)
    x,y = spot
    men = [(0,*turn(x-taker,y)),(0,*turn(x+3,y-16)),(1,*turn(x+wall,y)),(1,*turn(x+wall,y-2)),(1,*turn(x+wall+3,y-6))]
    def show(now,ball,stop=False):
        free.observe(now,ball and turn(*ball),() if stop else men,way,stop)
        if story:
            story.observe(now,ball and turn(*ball),[(*m,k) for k,m in enumerate(men)],[m[1:] for m in men],stop,way)
    now = start
    for part,ball,stop in ((away,None,True),(play,(40.,20.),False),(lies,spot,False)):
        for _ in range(round(part*10)):
            show(round(now,2),ball,stop)
            now += .1
    last = now-.1
    for k in range(1,9):
        show(round(last+k/10,2),(min(104.8,x+2.6*k),y+(34-y)*min(1.,2.6*k/(105-x))))
    return round(last,2)


class FreeKickTests(unittest.TestCase):
    def test_after_a_break_with_the_defenders_at_a_distance(self):
        for way in (1,-1):
            free = FreeKicks()
            last = lay(free,way=way)
            self.assertEqual(free.done,[(last,"a",23.6,14.)])
            self.assertEqual(free.stats(99),{"tendangan_bebas_a_laga":1,"tendangan_bebas_b_laga":0})

    def test_what_is_no_free_kick_near_the_goal(self):
        for name,new in dict(tanpa_jeda=dict(away=1.),bek_menempel=dict(wall=2.),tak_ada_penendang=dict(taker=9.),jauh=dict(spot=(60.,34.)),
                             sepak_pojok=dict(spot=(104.,67.)),lemparan=dict(spot=(85.,67.5)),penalti=dict(spot=(94.,34.)),
                             bola_lewat=dict(lies=.4),sudah_lama_main=dict(play=4.)).items():
            with self.subTest(name):
                free = FreeKicks()
                lay(free,**new)
                self.assertEqual(free.done,[])

    def test_the_kick_itself_a_cross_and_later_play(self):
        free = FreeKicks()
        free.done = [(100.,"b",23.5,13.7)]
        self.assertEqual([free.before(t,"b") for t in (101.,104.,115.)],["TENDANGAN BEBAS","UMPAN TENDANGAN BEBAS",""])
        self.assertEqual(free.before(101.,"a"),"")
        free.done = [(100.,"b",30.9,24.1)]          # from the wing nobody shoots at once
        self.assertEqual(free.before(101.5,"b"),"UMPAN TENDANGAN BEBAS")


class GoalTests(unittest.TestCase):
    def goal(self,free=True):
        story,kicks = GoalStory(),FreeKicks()
        last = lay(kicks,100.,story=story)
        story.free = kicks if free else None
        return story,kicks,story.goal(last+.3,"a",1,[(last+.3,"a",23.)],())

    def test_a_goal_straight_from_the_kick(self):
        story,kicks,found = self.goal()
        self.assertEqual(found["jenis"],"TENDANGAN BEBAS")
        self.assertEqual(story_text(found,"LIV","ASM").split(",")[0],"tendangan bebas langsung")
        self.assertNotIn("penembak bebas",story_text(found))
        self.assertEqual(story.stats(999)["pola_gol_a"],"tendangan bebas langsung 1")
        self.assertEqual(free_kick_text(kicks,story.goals,NAMES),"TENDANGAN BEBAS DEKAT GAWANG:  LIV 1x (1 gol)")

    def test_other_goals_keep_their_pattern(self):
        self.assertNotIn("BEBAS",self.goal(False)[2]["jenis"])
        self.assertEqual(free_kick_text(FreeKicks(),[(5.,"a",None)],NAMES),"")


class SignalTests(unittest.TestCase):
    def test_the_signal(self):
        self.assertEqual(signal_text(KICK,0,23.6,["LIV","ASM"]),"TENDANGAN BEBAS!  ASM 24 meter dari gawang LIV")
        weak = WeakSpots()
        weak.kick = 10.,1,23.6
        self.assertEqual((goal_near(weak,11.),goal_near(weak,14.)),((KICK,1,23.6),None))

    def test_kept_after_a_restart_and_older_files_still_open(self):
        p,new = MatchPatterns(),MatchPatterns()
        p.free.done.append((5.,"a",23.6,14.))
        data = json.loads(json.dumps(snapshot(p)))
        restore(new,data,100.,swapped=True)
        self.assertEqual(new.free.done,[(105.,"b",23.6,14.)])
        self.assertIs(new.story.free,new.free)
        del data["free_kicks"]
        restore(MatchPatterns(),data,100.)


if __name__=="__main__":
    unittest.main()
