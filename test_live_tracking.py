import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

from ball_check import BallCheck
from ball_tracker import BallTracker
from dashboard import yolo_status
from vision_yolo import dark_kit_votes


class LiveTrackingTests(unittest.TestCase):
    def test_navy_and_charcoal(self):
        for color in [(34,51,105),(51,48,54)]:
            self.assertGreater(dark_kit_votes(np.full((8,6,3),color,np.uint8)),0)
        for color in [(54,115,43),(155,33,42),(215,218,224)]:
            self.assertEqual(dark_kit_votes(np.full((8,6,3),color,np.uint8)),0)

    def test_highlight_needs_classifier_and_proximity(self):
        image = np.full((360,640,3),(54,115,43),np.uint8)
        cv2.circle(image,(200,150),3,(175,175,175),-1)
        check = BallCheck.__new__(BallCheck)
        check.scores = lambda source,spots:[3]*len(spots)
        self.assertTrue(check.near_track(image,(199,150)))
        self.assertFalse(check.near_track(image,(250,150)))
        check.scores = lambda source,spots:[-4]*len(spots)
        self.assertFalse(check.near_track(image,(199,150)))

    def test_local_measurement_before_zoom(self):
        tracker = BallTracker()
        local = Mock(return_value=[(206,151,.82)])
        zoom = Mock(return_value=[])
        tracker.update([(200,150,.93)],10,(0,0))
        tracker.update([],10.2,(4,0),local_search=local,search=zoom)
        local.assert_called_once()
        zoom.assert_not_called()
        self.assertTrue(tracker.measured)
        tracker.update([],10.3,None,local_search=local)
        local.assert_called_once()

    def test_analysis_rate_expires(self):
        tracker = NS(body=NS(device="GPU"),recovery=NS(frames=[10,10.2,10.4],recovered=1))
        self.assertIn("GPU",yolo_status(tracker,10.4))
        self.assertIn("5.0 FPS",yolo_status(tracker,10.4))
        self.assertIn("Pulih 1",yolo_status(tracker,10.4))
        self.assertNotIn("5.0 FPS",yolo_status(tracker,12))
