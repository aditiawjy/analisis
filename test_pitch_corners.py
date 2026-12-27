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
        view = pm.Projection(500,170,.62,pm.BASE+pm.ROW*170,52.5,34)
        image = np.full((360,640,3),(70,130,45),np.uint8)
        if boards:
            image[:,430:] = (60,60,75)
        cv2.line(image,(round(view.column(52.5,45)),45),(round(view.column(52.5,330)),330),(225,235,225),2)
        a = np.linspace(0,2*np.pi,200)
        dy = np.array([view.row(34+9.15*q) for q in np.sin(a)])-view.y
        x = view.x+view.slope*dy+9.15*(view.scale+pm.GROW*dy)*np.cos(a)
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

    def test_the_foot_of_the_boards_is_no_box_front(self):
        """MEX-ARG, 59:41: ARG's corner was missed, because the boards behind the goal were taken for the box."""
        import cv2
        import numpy as np
        import pitch_mapper as pm
        view = pm.Projection(330,70,.45,pm.BASE+pm.ROW*70,88.5,13.84)
        near,far = [(round(view.column(88.5,y)),y) for y in (359,70)]
        for boards in (False,True):
            image = np.full((360,640,3),(62,124,52),np.uint8)
            if boards:
                cv2.fillPoly(image,[np.int32([far,(640,70),(640,359),near])],(150,84,76))
            cv2.line(image,far,near,(235,235,235),2)
            cv2.line(image,far,(639,70),(235,235,235),2)
            for line,picture in ((88.5,image),(16.5,image[:,::-1].copy())):
                found = pm.anchor(cv2.cvtColor(picture,cv2.COLOR_RGB2GRAY),None,picture)
                self.assertEqual(found and found.field_x,None if boards else line)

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

    # Corners read off two pictures of AUS-KOR; the touchline and the corner
    # flag were not used for the map, so they test it.
    PICTURE = [[244,50],[393,50],[509,178],[227,184]]

    def test_near_touchline_of_a_real_picture(self):
        import numpy as np
        import pitch_mapper as pm
        view = pm.from_outline(pm.PenaltyOutline(1,np.float32(self.PICTURE),0))
        self.assertAlmostEqual(view.ground(230,184)[1],54.16,delta=1)
        self.assertAlmostEqual(view.row(68),298,delta=8)
        # A winger near the corner flag is not in front of the goal.
        x,y = view.ground(469,237)
        self.assertAlmostEqual(x,101,delta=2.5)
        self.assertAlmostEqual(y,61,delta=2)

    def test_row_and_column_undo_ground(self):
        import pitch_mapper as pm
        view = pm.Projection(300,60,.2,9.6,88.5,13.84)
        for u,v in ((88.5,54.16),(100,34),(70,60),(80,5)):
            y = view.row(v)
            a,b = view.ground(view.column(u,y),y)
            self.assertAlmostEqual(a,u,places=6)
            self.assertAlmostEqual(b,v,places=6)

    def test_unseen_corner_follows_the_camera(self):
        import numpy as np
        import pitch_mapper as pm
        for corners in ([[244,-86],[372,-86],[509,178],[227,184]],[[244,50],[393,50],[900,380],[150,380]]):
            box = pm.complete(pm.PenaltyOutline(1,np.float32(corners),3.),6.5)
            self.assertEqual(box.stamp,3.)
            self.assertAlmostEqual(box.corners[0,1],50,delta=8)
            self.assertAlmostEqual(box.corners[3,1],184,delta=12)
        whole = pm.PenaltyOutline(1,np.float32(self.PICTURE),0)
        self.assertIs(pm.complete(whole),whole)

    def test_zoom_is_learned_from_whole_boxes(self):
        import numpy as np
        from unittest.mock import patch
        import pitch_mapper as pm
        mapper = pm.PitchMapper()
        frame = np.zeros((360,640,3),np.uint8)
        self.assertEqual(mapper.base,pm.BASE)
        for i in range(6):
            with patch.object(pm,"penalty_outline",return_value=pm.PenaltyOutline(1,np.float32(self.PICTURE),i*.2)):
                mapper.update(frame,i*.2,(0,0))
        self.assertAlmostEqual(mapper.base,6.4,delta=.4)

    def test_arc_of_the_box_is_no_centre_circle(self):
        import numpy as np
        import pitch_mapper as pm
        turf = np.zeros((90,160),np.uint8)
        turf[14:] = 1                                   # boards above row 56
        self.assertTrue(pm.reaches_touchline(pm.Projection(330,180,.05,16,52.5,34),turf))
        self.assertFalse(pm.reaches_touchline(pm.Projection(330,66,.05,10.5,52.5,34),turf))

    def test_line_ends_stay_inside_the_picture(self):
        import cv2
        import numpy as np
        from unittest.mock import patch
        import pitch_mapper as pm
        gray = np.full((360,640),105,np.uint8)
        cv2.line(gray,(300,200),(320,359),220,2)
        found = np.float32([[[300,200,320,360.4]],[[-.6,-.3,640.2,90]]])
        with patch.object(cv2,"createLineSegmentDetector") as detector:
            detector.return_value.detect.return_value = (found,)
            lines = pm.line_segments(gray)
        self.assertGreaterEqual(lines.min(),0)
        self.assertLessEqual(lines[...,[0,2]].max(),639)
        self.assertLessEqual(lines[...,[1,3]].max(),359)
        pm.anchor(gray,lines)                           # used to raise IndexError

    def test_whole_box_beats_a_single_corner(self):
        import numpy as np
        from unittest.mock import patch
        import pitch_mapper as pm
        frame = np.zeros((360,640,3),np.uint8)
        wrong = pm.Projection(320,74,.4,10.3,16.5,13.84)
        mapper = pm.PitchMapper()
        with patch.object(pm,"penalty_outline",return_value=pm.PenaltyOutline(1,np.float32(self.PICTURE),1.)), \
                patch.object(pm,"anchor",return_value=wrong):
            mapper.update(frame,1.,None)
        self.assertEqual(mapper.view.field_x,88.5)

    def test_goal_area_corner_does_not_place_the_box(self):
        import numpy as np
        from unittest.mock import patch
        import pitch_mapper as pm
        # A free kick: the wall hides the arc, and the six-yard corner is clear.
        corners = np.float32([[270,69],[472,69],[619,251],[270,251]])
        frame = np.zeros((360,640,3),np.uint8)
        for mirrored in (False,True):
            box,side = corners.copy(),1
            corner = pm.Projection(402.6,91.4,.64,12.05,88.5,13.84)
            if mirrored:
                box[:,0] = 640-box[:,0]
                side = -1
                corner = pm.Projection(237.4,91.4,-.64,12.05,16.5,13.84)
            mapper = pm.PitchMapper()
            with patch.object(pm,"penalty_outline",return_value=pm.PenaltyOutline(side,box,1.)), \
                    patch.object(pm,"anchor",return_value=corner):
                mapper.update(frame,1.,None)
            ball = mapper.view.ground(124 if side==1 else 516,198)
            depth = 105-ball[0] if side==1 else ball[0]
            self.assertTrue(23<=depth<=30,depth)          # it was 37 m away before

    def test_unconfirmed_map_gives_way_to_repeated_lines(self):
        import numpy as np
        from unittest.mock import patch
        import pitch_mapper as pm
        frame = np.zeros((360,640,3),np.uint8)
        mapper = pm.PitchMapper()
        mapper.lock(pm.Projection(205,55,-.4,9.8,52.5,34),0.)
        seen = []
        for i in range(1,6):
            now = i*.2
            with patch.object(pm,"penalty_outline",return_value=pm.PenaltyOutline(1,np.float32(self.PICTURE),now)), \
                    patch.object(pm,"anchor",return_value=None):
                mapper.update(frame,now,(0,0))
            seen.append(mapper.view.field_x)
        self.assertEqual(seen[0],52.5)
        self.assertEqual(seen[-1],88.5)

    def test_box_without_a_visible_corner_gives_no_map(self):
        import numpy as np
        import pitch_mapper as pm
        box = pm.PenaltyOutline(1,np.float32([[400,-60],[600,-60],[800,350],[380,350]]),0)
        self.assertIsNone(pm.from_outline(box))


if __name__ == "__main__":
    unittest.main()
