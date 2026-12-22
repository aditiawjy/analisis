import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from pitch_mapper import PitchMapper, PenaltyOutline, align_front, track_visible
from vision_yolo import is_lime, keeper_tint
from player_tracker import PenaltyTracker
from ball_tracker import BallEntries


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.box = PenaltyOutline(1,np.float32([[300,60],[500,60],[600,300],[300,300]]),0)

    def test_track_profile_and_manual_switch(self):
        rgb = np.full((360,640,3),[66,129,55],np.uint8)
        rgb[:25] = [131,96,75]
        self.assertFalse(track_visible(rgb))
        rgb[:25] = [205,149,152]
        pitch = PitchMapper()
        pitch.update(rgb,1,None)
        self.assertTrue(pitch.wide)
        pitch.profile = "15/20"
        pitch.update(rgb,2,(0,0))
        self.assertFalse(pitch.wide)
        pitch.profile = "16"
        pitch.update(np.zeros_like(rgb),3,None)
        self.assertTrue(pitch.wide)

    def test_realign_and_reject_absent_line(self):
        gray = np.full((360,640),105,np.uint8)
        self.assertIsNone(align_front(gray,self.box))
        cv2.line(gray,(312,60),(312,300),160,2)
        gray[140:172] = 105
        result = align_front(gray,self.box)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.corners[[0,3],0],312,atol=2)

    def test_yellow_keeper_not_white_kit(self):
        self.assertTrue(keeper_tint(np.full((8,5,3),[183,196,117],np.uint8)))
        self.assertFalse(keeper_tint(np.full((8,5,3),[190,196,181],np.uint8)))

    def test_lime_keeper_is_no_white_player(self):
        lime,white,referee,grass = (np.full((8,5,3),c,np.uint8) for c in (
            (180,217,155),(205,212,186),(110,215,125),(80,125,55)))
        self.assertTrue(is_lime(lime))
        for other in (white,referee,grass,lime[:0]):
            self.assertFalse(is_lime(other))
        half = grass.copy()
        half[:4] = 180,217,155                                  # a small shirt with turf around it
        self.assertTrue(is_lime(half))

    def test_off_ball_from_identified_teammate(self):
        boxes = PenaltyTracker()
        ball = NS(measured=True,point=(325,160),discontinuity=False)
        body = NS(shift=(0,0),ball=ball,ids={},sizes={},pitch=NS(view=None,outline=self.box))
        tracker = NS(body=body,orientation=NS(manual=True),direction=1,teams=("A","B"))
        sample = NS(seen=True,owner=0,identity=11)
        for stamp,x in [(0,290),(.25,312)]:
            body.ids = {(x,150):12}
            body.sizes = {(x,150):(12,22)}
            tracker.visible = [[(x,150)],[]]
            tracker.feet = lambda: [(0,x,160)]
            boxes.observe(tracker,sample,stamp)
        self.assertEqual(boxes.stats(30,.25)["masuk_tanpa_bola_a"],1)

    def test_new_lock_cannot_complete_an_old_crossing(self):
        entries = BallEntries()
        ball = NS(measured=True,point=(250,180),discontinuity=False,method="Deteksi")
        body = NS(ball=ball,shift=(0,0),pitch=NS(outline=self.box))
        tracker = NS(body=body,orientation=NS(manual=True),direction=1,teams=("A","B"))
        entries.observe(tracker,0)
        ball.point = (370,180)
        ball.discontinuity = True
        entries.observe(tracker,.25)
        ball.discontinuity = False
        entries.observe(tracker,.5)
        self.assertFalse(entries.events)

    def test_manual_choice_survives_reopen(self):
        from dashboard import camera_choice
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"profile"
            for choice in ("16","15/20","Auto"):
                path.write_text(choice)
                self.assertEqual(camera_choice(path),choice)
            path.write_text("invalid")
            self.assertEqual(camera_choice(path),"Auto")

    def test_wide_front_and_lower_edge(self):
        gray = np.full((360,640),105,np.uint8)
        cv2.line(gray,(323,60),(323,282),160,2)
        cv2.line(gray,(323,282),(600,282),160,2)
        result = align_front(gray,self.box)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.corners[3],(323,282),atol=2)

    def test_record_consumes_all_kick_candidates(self):
        entries = BallEntries()
        for history in (entries.air,entries.motion,entries.flight):
            history.append((0,))
        entries.outside = (0,)
        entries.record(.5,"a",1,(85,34),(91,34))
        self.assertFalse(entries.outside or entries.air or entries.motion or entries.flight)

    def test_projected_line_without_outline(self):
        from pitch_mapper import Projection
        for side in (1,-1):
            p = PitchMapper()
            p.wide = True
            front = 88.5 if side==1 else 16.5
            p.view = Projection(300,96,0,11,front,13.84)
            rgb = np.full((360,640,3),95,np.uint8)
            cv2.line(rgb,(316,96),(310,330),(150,150,150),2)
            p.align_projection(rgb)
            self.assertAlmostEqual(p.view.column(front,96),316,delta=2)
            self.assertAlmostEqual(p.view.column(front,330),310,delta=2)

    def test_pale_keeper_only_near_goal(self):
        from vision_yolo import is_goal_tint
        pale = np.full((8,6,3),[192,201,169],np.uint8)
        white = np.full_like(pale,195)
        for x in (3,102):
            self.assertTrue(is_goal_tint((x,34),pale,white))
            self.assertFalse(is_goal_tint((x,34),white,white))
            self.assertFalse(is_goal_tint((x,15),pale,white))
        self.assertFalse(is_goal_tint((25,34),pale,white))
