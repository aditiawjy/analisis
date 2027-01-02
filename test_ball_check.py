import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import ball_check


def field(width=802,height=454):
    return np.full((height,width,3),(70,115,20),np.uint8)


class BallCheckTests(unittest.TestCase):
    def test_scores_follow_the_formula_for_one_and_many(self):
        c = self.check
        patches = list(np.random.default_rng(3).integers(0,255,(40,24,24,3),np.uint8))
        values = (ball_check.features(patches)-c.mean)/c.scale
        distance = ((values[:,None]-c.vectors[None,:2000])**2).sum(axis=2)
        rest = c.squares[2000:]-2*(values@c.vectors[2000:].T)+(values**2).sum(axis=1)[:,None]
        plain = np.exp(-c.gamma*np.concatenate((distance,rest),axis=1))@c.weights-c.bias
        for n in (1,2,40):
            np.testing.assert_allclose(c.patch_scores(patches[:n]),plain[:n],atol=1e-3)

    def setUp(self):
        self.check = ball_check.BallCheck()
        self.image = field()
        cv2.ellipse(self.image,(402,231),(6,3),0,0,360,(35,65,10),-1)
        cv2.circle(self.image,(401,227),4,(225,235,225),-1,cv2.LINE_AA)
        self.image = cv2.GaussianBlur(self.image,(3,3),0)
        self.spot = (401*640/802,227*360/454)

    def test_ball_is_accepted_and_strengthened(self):
        self.assertGreaterEqual(self.check(self.image,*self.spot),ball_check.SURE)
        kept = self.check.filter(self.image,[(*self.spot,.6)])
        self.assertEqual(kept,[(*self.spot,.85)])

    def test_hint_is_added_once(self):
        kept = self.check.filter(self.image,[(*self.spot,.9)],[self.spot])
        self.assertEqual(len(kept),1)
        self.assertEqual(self.check.filter(self.image,[],[self.spot]),[(*self.spot,.85)])

    def test_line_sock_and_grass_are_dropped(self):
        image = field()
        cv2.line(image,(100,60),(100,400),(225,235,225),3)
        cv2.rectangle(image,(298,200),(303,228),(235,235,235),-1)
        spots = [(100*640/802,200*360/454,.9),(300*640/802,226*360/454,.7),(500,200,.7)]
        self.assertEqual(self.check.filter(image,spots),[])

    def test_doubtful_ball_is_recognised_one_pixel_further(self):
        """BIH-NGA, 30 December: free balls scored -.2 to .2 because the brightest pixel lay beside the middle."""
        x,y = self.spot
        middle = lambda _,source,spots:[.5 if abs(a-x-1)<.1 and abs(b-y)<.1 else -.2 for a,b in spots]
        player = [(x,y-16,16.,36.,.8)]
        for closer,rows,found in ((.9,player,True),(.3,player,False),(.3,(),True)):
            with patch.object(ball_check.BallCheck,"scores",middle), \
                    patch.object(ball_check.BallCheck,"patch_scores",lambda _,patches:[closer]*len(patches)):
                best = self.check.second_look(self.image,[self.spot],[-.2],rows=rows)
            self.assertEqual(best is not None,found)
            if found:
                self.assertAlmostEqual(best[1][0],x+1)

    def test_clear_non_ball_gets_no_second_look(self):
        with patch.object(ball_check.BallCheck,"scores",lambda _,source,spots:[.9]*len(spots)):
            self.assertIsNone(self.check.second_look(self.image,[self.spot],[-.8]))

    def test_edge_of_picture_is_safe(self):
        self.assertTrue(np.isfinite(self.check(self.image,0,0)))
        self.assertTrue(np.isfinite(self.check(self.image,639,359)))

    def test_many_spots_score_the_same_as_one_by_one(self):
        spots = [self.spot,(0,0),(320,180),(639,359)]
        single = [self.check(self.image,*spot) for spot in spots]
        np.testing.assert_allclose(self.check.scores(self.image,spots),single,atol=1e-4)
        self.assertEqual(self.check.scores(self.image,[]),[])

    def test_missing_model_disables_checker(self):
        ball_check.load.cache_clear()
        with patch("ball_check.BallCheck",side_effect=FileNotFoundError("x")),patch("builtins.print"):
            self.assertIsNone(ball_check.load())
        ball_check.load.cache_clear()

    def test_damaged_model_disables_only_the_checker(self):
        whole = ball_check.MODEL.read_bytes()
        checker = ball_check.BallCheck
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bola.npz"
            # The end was never written, or a part in the middle holds something else.
            for data in (whole[:-len(whole)//6]+bytes(len(whole)//6),whole[:2_000_000]+bytes(4096)+whole[2_004_096:],b""):
                path.write_bytes(data)
                ball_check.load.cache_clear()
                with patch("ball_check.BallCheck",side_effect=lambda:checker(path)),patch("builtins.print") as said:
                    self.assertIsNone(ball_check.load())
                self.assertIn("git checkout -- models/bola.npz",said.call_args[0][0])
        ball_check.load.cache_clear()


class CertainBallTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.turf = np.full((360,640,3),(80,140,50),np.uint8)
        self.rows = [(400.,150.,16.,36.,.8)]

    def follow(self,sure):
        """A bright spot without a shadow, far from every player."""
        from ball_tracker import BallTracker
        self.turf[198:202,248:252] = 225
        ball = BallTracker()
        for i in range(5):
            ball.update([(250.,200.,.85)],i/6,(0.,0.),rgb=self.turf,rows=self.rows,sure=sure)
        return ball

    def test_clear_ball_shape_needs_no_shadow_or_movement(self):
        self.assertFalse(self.follow(None).measured)
        self.assertFalse(self.follow(lambda x,y:False).measured)
        self.assertTrue(self.follow(lambda x,y:True).measured)

    def test_certain_shape_outside_the_pitch_is_still_refused(self):
        from ball_tracker import BallTracker
        ball = BallTracker()
        ball.update([(250.,30.,.85)],0,(0.,0.),rgb=self.turf,rows=self.rows,sure=lambda x,y:True)
        self.assertFalse(ball.measured)

    def test_search_at_feet_returns_only_a_convincing_shape(self):
        import ball_check
        check = ball_check.BallCheck()
        self.turf[164:168,406:410] = 235
        for value,expected in ((.9,1),(ball_check.SURE,0)):
            with unittest.mock.patch.object(ball_check.BallCheck,"scores",lambda _,source,spots:[value]*len(spots)):
                found = check.at_feet(self.turf,self.rows)
            self.assertEqual(len(found),expected)
        self.assertEqual(check.at_feet(self.turf,[]),[])


if __name__ == "__main__":
    unittest.main()
