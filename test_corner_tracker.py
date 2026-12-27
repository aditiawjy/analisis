import unittest

from corner_tracker import CornerTracker, corner_side, near_corner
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
OPEN = View(88.5,(608,309),(440,109),(385,27))      # play at the flag: the corner stays at the edge
FAR = View(16.5,(-8662,11102),(75,324),(267,84))
WALL = View(16.5,(-1140,1427),(24,240),(196,67))
CROWD = [(105-d,34+k) for k,d in enumerate((1,2,8,9,10,11,12,14))]
LEFT = [(105-x,y) for x,y in CROWD]
TAKER = [(520,312,42)]                              # column and row of the feet, and the height, in pixels


class CornerTests(unittest.TestCase):
    def setUp(self):
        self.c = CornerTracker()

    def play(self,view,people,start,seconds,direction=1,stop=False,feet=None,ball=None,dead=False):
        feet = (TAKER if view is NEAR else ()) if feet is None else feet
        found = [self.c.observe(start+k*.2,view,people,direction,stop,ball,feet=feet,dead=dead) for k in range(int(seconds*5))]
        return [f for f in found if f]

    def test_near_and_far_corners(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,3),["a"])
        self.assertEqual(self.play(FAR,LEFT,60,3),["b"])
        self.assertEqual(self.c.stats(100),{"pojok_a_laga":1,"pojok_b_laga":1})
        self.assertEqual(self.c.stats(20)["pojok_b_laga"],0)

    def test_the_attacking_direction_decides_the_team(self):
        self.assertEqual(self.play(NEAR,CROWD,10,3,direction=-1),["b"])

    def test_it_waits_until_the_direction_is_known(self):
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

    # The camera for near corners

    def test_a_near_corner_without_a_break(self):
        """URY-POR, 6:00 and 36:34: the picture fades from play to the corner within a second."""
        self.assertEqual(self.play(OPEN,CROWD,0,20,feet=TAKER),[])
        self.assertEqual(self.play(NEAR,CROWD,20,3),["a"])

    def test_play_at_the_flag_is_no_corner(self):
        """URY-POR, 25:29 and NOR-SCO: free kicks and throw-ins there were taken for corners after a break."""
        self.play(None,(),0,3)
        self.assertEqual(self.play(OPEN,CROWD,10,5,feet=[(628,317,51)]),[])

    def test_somebody_has_to_stand_at_the_corner(self):
        self.play(None,(),0,3)
        self.assertEqual(self.play(NEAR,CROWD,10,3,feet=()),[])
        self.assertEqual(self.play(NEAR,CROWD,20,3,feet=[(380,300,42)]),[])
        self.assertEqual(self.play(NEAR,CROWD,30,3,feet=[(588,320,42)]),["a"])      # he may start beside the pitch

    def test_a_few_people_in_front_of_goal_are_enough_with_that_camera_only(self):
        """SWE-ITA, 76:36: ten waited close together and only four or five were found."""
        self.assertEqual(self.play(NEAR,CROWD[:1],0,3),[])
        self.assertEqual(self.play(NEAR,CROWD[2:4],10,3),[])
        self.assertEqual(self.play(NEAR,CROWD[2:5],20,3),["a"])
        self.play(None,(),50,3,stop=True)
        self.assertEqual(self.play(FAR,LEFT[:6],53,3),[])
        self.play(None,(),70,3,stop=True)
        self.assertEqual(self.play(FAR,LEFT[:7],73,3),["b"])

    def test_a_scene_that_passes_by_is_no_corner(self):
        self.assertEqual(self.play(NEAR,CROWD,0,.6),[])
        self.assertEqual(self.play(OPEN,CROWD,.6,3),[])
        found = [self.c.observe(10+k*.2,NEAR if k%3==0 else OPEN,CROWD,1,feet=TAKER) for k in range(20)]
        self.assertFalse(any(found))

    def test_recorded_cameras(self):
        """The camera as it was found in real pictures, those in front of goal, and who was near the flag."""
        def look(camera,people,feet):
            return near_corner(Projection(**dict(zip(("x","y","scale","slope","field_x","field_y"),camera))),people,feet)
        # URY-POR, 6:00, and NOR-SCO, where the taker stands beside the pitch.
        self.assertEqual(look((429.85,51.,8.9926,.3527,16.5,13.84),[(3.8,40.6),(9.9,29.2),(11.1,37.9)],[(12,314,46),(103,301,37)]),-1)
        self.assertEqual(look((179.11,43.47,8.9094,-.1542,88.5,13.84),[(92.3,29.4),(96.,32.1),(104.3,32.3)],[(588,287,42)]),1)
        # CHE-LEI, 55:52: he waits on the track around the pitch.
        self.assertEqual(look((430.38,51.,9.0161,.3533,16.5,13.84),[(5.1,41.6),(9.3,22.),(5.5,34.9)],[(147,353,48)]),-1)
        # A free kick by the flag, a throw-in there, and a dribble along the goal line.
        self.assertEqual(look((194.29,66.81,8.3576,-.1205,88.5,13.84),[(95.1,45.5),(95.8,46.7),(97.7,34.6)],[(486,327,44)]),0)
        self.assertEqual(look((245.73,49.,9.0395,-.1221,88.5,13.84),[(93.4,43.1),(96.5,29.5),(104.9,36.5)],[(628,317,51)]),0)
        self.assertEqual(look((392.48,51.,8.9452,.1226,16.5,13.84),[(6.1,53.1),(7.8,46.6),(5.8,33.1)],[(7,297,34)]),0)
        # CRO-NOR, 40:29: the linesman at the flag waves for a foul after a counter, with two people in front of goal.
        linesman = [(578,358,46)]
        self.assertEqual(look((184.1164,63.861,8.9486,-.142,88.5,13.84),[(101.,53.5),(101.6,23.3)],linesman),0)
        self.assertEqual(look((184.1164,63.861,8.9486,-.142,88.5,13.84),[(101.,33.5),(101.6,23.3),(99.,40.)],linesman),1)
        # The corner is not far enough inside: the camera only passes by, as after a goal celebrated at the flag.
        self.assertEqual(look((180.8844,60.6422,9.0245,-.1456,88.5,13.84),[(101.,33.5),(101.6,23.3),(99.,40.)],linesman),0)

    # Far corners

    def test_a_face_between_the_break_and_a_far_corner(self):
        self.play(None,(),0,3)
        self.play(None,(),10,4.8)
        self.assertEqual(self.play(FAR,LEFT,14.8,3),["b"])

    def test_a_crowd_in_open_play_is_no_corner(self):
        self.play(None,(),0,12)
        self.assertEqual(self.play(FAR,LEFT,12,3),[])

    def test_a_far_corner_without_a_break_while_the_clock_stands(self):
        """SVK-SVN, 67:18: the picture fades to the corner, and only the clock tells that the ball is out."""
        self.play(None,(),0,12)
        self.assertEqual(self.play(FAR,LEFT,12,3),[])
        self.assertEqual(self.play(FAR,LEFT,15,.4,dead=True),[])        # what came before does not count
        self.assertEqual(self.play(FAR,LEFT,15.4,2,dead=True),["b"])

    def test_a_free_kick_while_the_clock_stands_is_no_corner(self):
        few = [(d,30+k) for k,d in enumerate((2,7,8,8,9,10,10,11))]
        self.assertEqual(self.play(FAR,few,0,1.2,ball=(22,60),dead=True),[])
        self.assertEqual(self.play(FAR,LEFT,1.2,4,dead=True),[])        # they run up to it
        self.assertEqual(self.play(FAR,LEFT,5.2,3),[])
        self.assertEqual(self.play(FAR,LEFT,8.2,3,dead=True),["b"])     # the ball went out afterwards

    def test_a_moving_camera_is_no_far_corner(self):
        self.play(None,(),0,3)
        found = []
        for k in range(15):
            view = View(16.5,(-8662,11102),(75,300-6*k),(267,84))
            found.append(self.c.observe(10+k*.2,view,LEFT,1))
        self.assertFalse(any(found))

    def test_one_badly_read_picture_does_not_hide_a_far_corner(self):
        """Seen live: the second of four pictures put the near post 9 pixels lower."""
        def scene(posts):
            tracker = CornerTracker()
            for k in range(8):
                tracker.observe(k*.3,None,(),1)
            views = [View(16.5,(-8662,11102),(75,post),(267,84)) for post in posts]
            return [tracker.observe(10+k*.37,view,LEFT,1) for k,view in enumerate(views)]
        self.assertEqual(scene((298.2,307.2,300.1,300.1)),[None,None,None,"b"])
        self.assertEqual(scene((298.2,307.2,300.1)),[None]*3)
        self.assertEqual(scene((290,294,298,302,306)),[None]*5)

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
        self.assertEqual(corner_side(FAR,LEFT[:3])[0],0)
        self.assertEqual(near_corner(View(52.5,(505,308),(390,110),(343,28)),CROWD,TAKER),0)
        self.assertEqual(corner_side(View(52.5,(-8662,11102),(75,324),(267,84)),LEFT)[0],0)

    def test_joining_a_match_halfway_is_no_break(self):
        """AUS-QAT, 25:06: the app moved to this match while Australia attacked near the corner."""
        self.assertEqual(self.play(FAR,LEFT,0,6),[])
        self.play(None,(),6,2,stop=True)
        self.assertEqual(self.play(FAR,LEFT,8,3),["b"])

    def test_a_video_that_stalls_is_no_break(self):
        """KOR-JPN, 26:45: the stream stood still, and Japan had a goal kick afterwards."""
        self.play(None,(),0,3)
        for k in range(20):
            self.c.observe(3+k*.25,None,(),1,frozen=True)
        self.assertEqual(self.play(FAR,LEFT,8,5),[])
        self.play(None,(),13,2,stop=True)
        for k in range(8):
            self.c.observe(15+k*.25,None,(),1,frozen=True)      # it stalls after a real break
        self.assertEqual(self.play(FAR,LEFT,17,3),["b"])

    def test_a_picture_shown_again_does_not_stay_for_longer(self):
        for view,people,team in ((NEAR,CROWD,"a"),(FAR,LEFT,"b")):
            self.c = CornerTracker()
            self.play(None,(),0,3)
            again = lambda start,seconds:[self.c.observe(start+k*.2,None,(),1,again=True) for k in range(1,int(seconds*5)+1)]
            self.play(view,people,10,.4)
            self.assertEqual(again(10.2,1.4),[None]*7)
            self.assertEqual(self.play(view,people,11.8,.4),[])
            self.assertEqual(self.play(view,people,12.2,.6),[team])        # it did stay, once the video ran on
            self.assertIn(round(self.c.done[0][0],1),(12.2,12.4))
            # Nor is a stall a break, and the time to wait for the scene stands still as well.
            self.play(None,(),12.8,20)
            again(32.6,2.6)
            self.assertEqual(self.play(FAR,LEFT,35.4,3),[])

    def test_a_ball_that_is_played_is_no_far_corner(self):
        def scene(start,place):
            found = [self.c.observe(start+k*.25,FAR,LEFT,1,ball=place(k)) for k in range(16)]
            return [f for f in found if f]
        self.play(None,(),0,3)
        self.assertEqual(scene(10,lambda k:(5+k*1.6,60-k)),[])
        self.assertEqual(scene(40,lambda k:(.2,.5)),["b"])                          # it lies at the corner
        self.assertEqual(scene(80,lambda k:(11,34) if k%2 else (.2,.5)),["b"])      # two spots taken for the ball

    def test_a_ball_that_lies_ready_elsewhere_is_no_far_corner(self):
        """URY-POR, 10:26 in the net and 25:29 a free kick: everybody waits in front of goal as well."""
        few = [(d,30+k) for k,d in enumerate((2,7,8,8,9,10,10,11))]
        for spot in ((22,60),(1,34)):
            self.c = CornerTracker()
            self.play(None,(),0,3)
            self.assertEqual(self.play(FAR,few,10,1.2,ball=spot),[])
            self.assertEqual(self.play(FAR,LEFT,11.2,4),[])         # not after the kick either, until the next break
            self.play(None,(),20,3,stop=True)
            self.assertEqual(self.play(FAR,LEFT,23,3,ball=(11,34)),["b"])          # the penalty spot is taken for it at times

    def test_a_replay_starts_everything_again(self):
        self.play(None,(),0,3)
        self.play(NEAR,CROWD,10,.4)
        self.play(NEAR,CROWD,10.4,3,stop=True)
        self.assertEqual(self.c.done,[])
        self.assertEqual(self.play(NEAR,CROWD,14,3),["a"])


if __name__ == "__main__":
    unittest.main()
