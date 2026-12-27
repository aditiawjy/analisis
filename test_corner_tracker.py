import unittest

from corner_tracker import CornerTracker, corner_side
from pitch_mapper import Projection


# Cameras fitted to recorded corners: near side, far side, and open play on the wing.
class View:
    """The rows of the near corner, near post and far corner, and their columns, on the goal line."""
    def __init__(self,front,near,post,far):
        self.field_x,self.points = front,((67.9,near),(37.7,post),(.1,far))

    def row(self,v):
        return next(y for u,(_,y) in self.points if abs(u-v)<.01)

    def column(self,line,y):
        return next(x for _,(x,row) in self.points if row==y)


NEAR = View(88.5,(505,308),(390,110),(343,28))
FAR = View(16.5,(-8662,11102),(75,324),(267,84))
WALL = View(16.5,(-1140,1427),(24,240),(196,67))
CROWD = [(105-d,34+k) for k,d in enumerate((1,2,8,9,10,11,12,14))]
LEFT = [(105-x,y) for x,y in CROWD]


class CornerTests(unittest.TestCase):
    def setUp(self):
        self.c = CornerTracker()

    def play(self,view,people,start,seconds,direction=1,stop=False):
        found = []
        for k in range(int(seconds*5)):
            found.append(self.c.observe(start+k*.2,view,people,direction,stop))
        return [f for f in found if f]

    def test_near_and_far_corners_after_a_break(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,3),["a"])
        self.assertEqual(self.play(FAR,LEFT,60,3),["b"])
        self.assertEqual(self.c.stats(100),{"pojok_a_laga":1,"pojok_b_laga":1})
        self.assertEqual(self.c.stats(20)["pojok_b_laga"],0)

    def test_the_attacking_direction_decides_the_team(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,3,direction=-1),["b"])

    def test_it_waits_until_the_direction_is_known(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,3,direction=None),[])
        self.assertEqual(self.play(None,(),13,.4,direction=-1),["b"])
        self.assertEqual(self.c.done,[(self.c.done[0][0],"b")])
        self.assertLess(self.c.done[0][0],12)       # when it happened, not when it was understood

    def test_the_same_scene_is_counted_once(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,8),["a"])
        self.assertEqual(self.play(NEAR,CROWD,21,2),[])

    def test_a_close_up_before_the_kick_does_not_count_it_twice(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,5),["a"])
        self.play(None,(),15,8,stop=True)
        self.assertEqual(self.play(NEAR,CROWD,25,4),[])
        self.play(None,(),29,14)
        self.play(None,(),43,4,stop=True)
        self.assertEqual(self.play(NEAR,CROWD,47,3),["a"])

    def test_six_people_are_enough_for_the_corner_camera_only(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD[:6],10,3),["a"])
        self.assertEqual(self.play(FAR,LEFT[:6],60,3),[])

    def test_a_crowd_in_open_play_is_no_corner(self):
        self.play(None,(),0,12)
        self.assertEqual(self.play(NEAR,CROWD,12,3),[])

    def test_a_moving_camera_is_no_far_corner(self):
        self.play(None,(),0,3)
        found = []
        for k in range(15):
            view = View(16.5,(-8662,11102),(75,300-6*k),(267,84))
            found.append(self.c.observe(10+k*.2,view,LEFT,1))
        self.assertFalse(any(found))

    def test_a_wall_at_a_free_kick_is_no_corner(self):
        wall = [(d,30+k) for k,d in enumerate((1,16,16,17,17,17,17,17))]
        self.assertEqual(corner_side(WALL,wall)[0],0)

    def test_a_free_kick_from_the_wing_is_no_corner(self):
        """Everybody waits in front of goal as well, but only the keeper stands on the line."""
        waiting = [(d,30+k) for k,d in enumerate((2,7,8,8,9,10,10,11))]
        self.play(None,(),0,3)
        self.assertEqual(self.play(FAR,waiting,10,5),[])
        self.play(None,(),20,3)
        self.assertEqual(self.play(FAR,waiting,30,.4),[])
        self.assertEqual(self.play(FAR,[*waiting,(1.5,38)],30.4,2),["b"])

    def test_a_goal_kick_with_an_empty_box_is_no_corner(self):
        self.assertEqual(corner_side(NEAR,CROWD[:3])[0],0)
        self.assertEqual(corner_side(View(52.5,(505,308),(390,110),(343,28)),CROWD)[0],0)

    def test_a_replay_starts_everything_again(self):
        self.play(None,(),0,3)
        self.play(NEAR,CROWD,10,.4)
        self.play(NEAR,CROWD,10.4,3,stop=True)
        self.assertEqual(self.c.done,[])
        self.assertEqual(self.play(NEAR,CROWD,14,3),["a"])

    def test_it_works_with_the_real_camera_model(self):
        view = Projection(345.,110.,.6,9.,88.5,34.)
        self.assertIn(corner_side(view,CROWD)[0],(0,1))


if __name__ == "__main__":
    unittest.main()
