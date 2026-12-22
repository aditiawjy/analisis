import unittest

import cv2
import numpy as np

from pitch_mapper import line_segments, penalty_outline


class BroadcastCorners(unittest.TestCase):
    def detect(self,image):
        segments = cv2.createLineSegmentDetector().detect(image)[0]
        return penalty_outline(image,segments,1.)

    def test_lines_are_reused_only_for_the_same_picture(self):
        image = np.full((360,640),100,np.uint8)
        cv2.line(image,(100,60),(300,200),220,3)
        first = line_segments(image)
        self.assertIs(line_segments(image.copy()),first)
        image[:] = 100
        self.assertIsNone(line_segments(image))

    def test_full_box_both_directions(self):
        image = np.full((360,640),100,np.uint8)
        cv2.polylines(image,[np.int32([[160,80],[365,77],[555,304],[135,316]])],True,216,2)
        for sign,frame in ((1,image),(-1,cv2.flip(image,1))):
            box = self.detect(frame)
            self.assertIsNotNone(box)
            self.assertEqual(box.side,sign)
            self.assertAlmostEqual(box.corners[0,1],80,delta=5)
            self.assertAlmostEqual(box.corners[3,1],316,delta=5)

    def test_cropped_box_with_touchline(self):
        image = np.full((360,640),100,np.uint8)
        cv2.line(image,(0,92),(395,87),200,2)
        cv2.line(image,(395,87),(585,359),200,2)
        cv2.polylines(image,[np.int32([[135,359],[155,154],[440,150]])],False,219,2)
        box = self.detect(image)
        self.assertIsNotNone(box)
        self.assertEqual(box.side,1)
        self.assertAlmostEqual(box.corners[0,1],154,delta=5)

    def test_halfway_line_next_to_advertising(self):
        image = np.full((360,640),100,np.uint8)
        image[50:70:2] = 225
        cv2.line(image,(0,76),(639,76),175,1)
        cv2.line(image,(255,76),(260,359),215,2)
        cv2.ellipse(image,(258,240),(171,64),0,0,360,201,1)
        self.assertIsNone(self.detect(image))

    def test_short_visible_box_with_extended_goal_line(self):
        image = np.full((360,640),100,np.uint8)
        cv2.polylines(image,[np.int32([[265,50],[410,50],[535,185],[250,190]])],True,220,2)
        cv2.line(image,(535,185),(635,293),213,2)
        box = self.detect(image)
        self.assertIsNotNone(box)
        np.testing.assert_allclose(box.corners,[[265,50],[410,50],[535,185],[250,190]],atol=10)


class NestedBoxTests(unittest.TestCase):
    def test_goal_area_does_not_replace_the_penalty_area(self):
        from unittest.mock import patch
        import numpy as np
        import pitch_mapper as pm
        big = np.float32([[400, 126], [160, 124], [-70, 450], [425, 456]])
        small = np.float32([[210, 184], [-84, 175], [-520, 497], [57, 514]])
        frame = np.zeros((360, 640, 3), np.uint8)
        mapper = pm.PitchMapper()
        for now, corners, expected in ((1.0, big, big), (1.2, small, big), (2.5, small, small)):
            with patch.object(pm, "penalty_outline", return_value=pm.PenaltyOutline(-1, corners, now)):
                mapper.update(frame, now, (0, 0))
            np.testing.assert_allclose(mapper.outline.corners, expected)


class HalfwayTests(unittest.TestCase):
    def test_halfway_line_is_never_the_box_front(self):
        from unittest.mock import patch
        import numpy as np
        import pitch_mapper as pm
        corners = np.float32([[300, 120], [540, 120], [780, 450], [300, 450]])
        frame = np.zeros((360, 640, 3), np.uint8)
        for x, kept, line in ((300, False, 52.5), (400, True, 88.5), (-200, True, 52.5)):
            mapper = pm.PitchMapper()
            half = pm.Projection(x, 180, 0., 16., 52.5, 34.)
            with patch.object(pm, "penalty_outline", return_value=pm.PenaltyOutline(1, corners, 1.)), \
                    patch.object(pm, "anchor", return_value=half):
                mapper.update(frame, 1., None)
            self.assertEqual(mapper.outline is not None, kept)
            # A false halfway line is replaced by the map of the box.
            self.assertEqual(mapper.view.field_x, line)


class WiderMapTests(unittest.TestCase):
    """The map also comes from the box and from a slanted halfway line."""
    def halfway(self,boards=False):
        import cv2
        import numpy as np
        import pitch_mapper as pm
        view = pm.Projection(500,170,.62,10+.038*170,52.5,34)
        image = np.full((360,640,3),(70,130,45),np.uint8)
        if boards:
            image[:,430:] = (60,60,75)
        cv2.line(image,(round(view.column(52.5,45)),45),(round(view.column(52.5,330)),330),(225,235,225),2)
        a = np.linspace(0,2*np.pi,200)
        radius = view.scale*9.15
        dy = .45*radius*np.sin(a)/(1-.156*np.sin(a))
        x = view.x+view.slope*dy+(radius+.348*dy)*np.cos(a)
        cv2.polylines(image,[np.int32(np.c_[x,view.y+dy])],True,(225,235,225),2)
        return pm,image,cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)

    def test_slanted_halfway_line_is_mapped_on_grass(self):
        pm,image,gray = self.halfway()
        found = pm.anchor(gray,None,image)
        self.assertEqual(found.field_x,52.5)
        self.assertAlmostEqual(found.x,500,delta=12)
        self.assertAlmostEqual(found.y,170,delta=12)

    def test_circle_over_the_boards_is_not_a_halfway_line(self):
        pm,image,gray = self.halfway(True)
        self.assertIsNone(pm.anchor(gray,None,image))

    def test_box_front_gives_the_map(self):
        import numpy as np
        import pitch_mapper as pm
        for side in (-1,1):
            x = 320+100*side
            box = pm.PenaltyOutline(side,np.float32([[x,80],[x+side*215,80],[x+side*400,410],[x-side*20,410]]),0)
            view = pm.from_outline(box)
            u,v = view.ground(x,80)
            self.assertAlmostEqual(u,52.5+36*side,places=3)
            self.assertAlmostEqual(v,13.84,places=3)
            outside = view.ground(x-side*60,80)[0]
            self.assertLess(abs(outside-52.5),36)

    def test_box_without_a_visible_corner_gives_no_map(self):
        import numpy as np
        import pitch_mapper as pm
        box = pm.PenaltyOutline(1,np.float32([[400,-60],[600,-60],[800,350],[380,350]]),0)
        self.assertIsNone(pm.from_outline(box))


if __name__ == "__main__":
    unittest.main()
