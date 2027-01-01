import unittest
from types import SimpleNamespace

import numpy as np

from ball_check import BallCheck, load
from monitor_video import NextPicture
from pitch_mapper import line_segments
from player_tracker import PlayerTracker
from vision_yolo import Ahead, people


class NextPictureTests(unittest.TestCase):
    def picture(self,value=0,height=20):
        return np.full((height,40,3),value,np.uint8)

    def test_every_picture_comes_one_later_with_its_own_moment(self):
        queue,started = NextPicture(),[]
        tracker = SimpleNamespace(prepare=lambda rgb:started.append(rgb) or len(started))
        a,b,c = map(self.picture,range(3))
        self.assertIsNone(queue.swap(a,1.,tracker))
        rgb,taken,ahead = queue.swap(b,2.,tracker)
        self.assertIs(rgb,a)
        self.assertEqual((taken,ahead,len(started)),(1.,1,2))
        rgb,taken,ahead = queue.swap(c,3.,tracker,False)        # nothing is started during a pause
        self.assertEqual((taken,ahead,len(started)),(2.,2,2))
        self.assertIsNone(queue.swap(a,4.,tracker)[2])

    def test_nothing_is_carried_over_a_break(self):
        queue,tracker = NextPicture(),SimpleNamespace(prepare=lambda rgb:None)
        queue.swap(self.picture(),1.,tracker)
        queue.clear()
        self.assertIsNone(queue.swap(self.picture(),2.,tracker))
        self.assertIsNone(queue.swap(self.picture(height=30),3.,tracker))       # the video was moved


class AheadTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((360,640,3),np.uint8)
        self.image[:] = 40,120,40
        self.image[200:203,100:500] = 230
        output = np.zeros((1,84,8400),np.float32)
        output[0,:5,0] = 320,340,12,34,.8
        self.runs = 0
        def run(names,inputs):
            self.runs += 1
            self.seen = inputs["images"]
            return [output]
        self.engine = SimpleNamespace(run=run)

    def test_the_same_people_and_lines_without_a_second_run(self):
        alone = people(self.image,self.engine)
        tensor = self.seen
        ahead = Ahead(self.image,self.engine)
        self.assertEqual(people(ahead.rgb,self.engine,ahead=ahead),alone)
        self.assertEqual((self.runs,len(alone)),(2,1))
        np.testing.assert_array_equal(self.seen,tensor)
        np.testing.assert_array_equal(line_segments(ahead.gray),ahead.lines.result())

    def test_ball_spots_found_beforehand_change_nothing(self):
        self.image[100:103,300:303] = 255
        check = load()
        self.assertIsInstance(check,BallCheck)
        self.assertEqual(check.sweep(self.image,known=check.bright_spots(self.image)),check.sweep(self.image))

    def test_work_for_another_picture_is_not_used(self):
        tracker,seen = PlayerTracker(),[]
        def detect(*_):
            seen.append(tracker.body.ahead)
            return []
        tracker.body = SimpleNamespace(detect=detect,generation=0,ahead=None,ids={},engine=self.engine)
        for ahead in (Ahead(self.image,self.engine),Ahead(self.image.copy(),self.engine)):
            tracker.ahead = ahead
            try:
                tracker.observe(self.image,1.)
            except AttributeError:
                pass            # the stand-in has no more than the detection needs
        self.assertIs(seen[0].source,self.image)
        self.assertIsNone(seen[1])
        self.assertIsNone(tracker.ahead)


if __name__ == "__main__":
    unittest.main()
