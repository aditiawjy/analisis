import unittest

import cv2
import numpy as np

import ball_check


def pitch():
    image = np.zeros((383,681,3),np.uint8)
    image[:] = (70,140,50)
    return image


def at(spots,x,y):
    return any(abs(a*681/640-x)<3 and abs(b*383/360-y)<3 for a,b in spots)


class SweepTests(unittest.TestCase):
    def test_ball_far_from_players_is_a_candidate_and_a_line_is_not(self):
        image = pitch()
        cv2.line(image,(100,60),(100,330),(230,235,230),3)
        cv2.circle(image,(400,200),3,(235,235,235),-1)
        spots = ball_check.small_spots(image)
        self.assertTrue(at(spots,400,200))
        self.assertFalse(any(abs(x*681/640-100)<4 and 80<y<300 for x,y in spots))

    def test_name_panels_scoreboard_and_dark_areas_are_skipped(self):
        image = pitch()
        image[250:320,250:420] = (40,40,45)
        for x,y in ((60,350),(620,350),(300,20),(330,285)):
            cv2.circle(image,(x,y),3,(235,235,235),-1)
        self.assertEqual([s for s in ball_check.small_spots(image) if at([s],60,350) or at([s],620,350)
                          or at([s],300,20) or at([s],330,285)],[])

    def test_only_convincing_shapes_are_returned(self):
        check = object.__new__(ball_check.BallCheck)
        image = pitch()
        for x in (200,300,400):
            cv2.circle(image,(x,200),3,(235,235,235),-1)
        check.scores = lambda source,spots: [.9 if at([s],300,200) else ball_check.AT_FEET-.05 for s in spots]
        found = check.sweep(image)
        self.assertEqual(len(found),1)
        self.assertTrue(at([found[0][:2]],300,200))
        check.scores = lambda source,spots: [-1.]*len(spots)
        self.assertEqual(check.sweep(image),[])

    def test_empty_pitch(self):
        self.assertEqual(ball_check.small_spots(pitch()),[])


if __name__ == "__main__":
    unittest.main()
