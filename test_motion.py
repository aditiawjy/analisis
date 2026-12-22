import unittest

import numpy as np

from monitor_video import estimate_camera_and_player_motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.scene = np.random.default_rng(42).uniform(0, 180, (96, 128)).astype(np.float32)
        self.previous = self.scene[16:80, 16:112]

    def test_camera_only(self):
        for x, y in [(0, 0), (7, 0), (-7, 0), (4, -5), (-3, 6)]:
            with self.subTest(x=x, y=y):
                current = self.scene[16+y:80+y, 16+x:112+x]
                pan, dx, motion, _ = estimate_camera_and_player_motion(self.previous, current, 2, 3)
                self.assertEqual(dx, 2 * x)
                self.assertAlmostEqual(pan, np.hypot(2 * x, 3 * y))
                self.assertEqual(motion, 0)

    def test_local_change_during_pan(self):
        current = self.scene[16:80, 24:120].copy()
        current[20:24, 30:36] += 50
        _, _, motion, _ = estimate_camera_and_player_motion(self.previous, current, 1, 1)
        self.assertAlmostEqual(motion, 100 * 24 / (64 * 88))


class PitchTests(unittest.TestCase):
    def test_candidates(self):
        from radar import detect_pitch
        rgb = np.full((360, 640, 3), (50, 135, 40), dtype=np.uint8)
        for x in (90, 150, 200, 240):
            rgb[170:190, x:x+8] = (205, 45, 30)
        rgb[144:216, 40:75] = 235
        rgb[180:184, 120:124] = 230
        players, ball, net = detect_pitch(rgb)
        self.assertEqual((len(players), ball, net), (4, (122, 182), (75, 180)))
        rgb[190:194, 320:324] = 230
        self.assertIsNone(detect_pitch(rgb)[1])

    def test_activity(self):
        from monitor_video import PitchActivity
        activity = PitchActivity()
        args = ([(90, 180), (155, 180)], (122, 182), False, 0, (75, 180))
        self.assertNotIn("gawang", activity.observe(0, *args))
        self.assertIn("gawang", activity.observe(.4, *args))
        self.assertEqual(activity.observe(.5, [], None, True, 55), "Pergantian kamera")
        self.assertNotIn("gawang", activity.observe(.6, *args))
        self.assertEqual(activity.observe(.9, [], None, False, 55), "Kamera bergerak cepat")

    def test_freeze_and_recovery(self):
        from auto_record import LiveAnalysis
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import csv
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.live.csv"
            live = LiveAnalysis(path, None)
            live.tesseract = None
            frame = np.random.default_rng(1).integers(40, 165, (270, 480, 4), dtype=np.uint8)
            for t in (0, .5, 1, 1.5, 2, 2.5, 3):
                live.analyze_frame(frame, t, False)
            live.analyze_frame(frame + 10, 3.5, False)
            with path.open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-2]["tempo"], "TERPUTUS")
            self.assertEqual(rows[-2]["tekanan_detik"], "")
            self.assertNotEqual(rows[-1]["tempo"], "TERPUTUS")

    def test_line_and_high_ball(self):
        from radar import detect_pitch
        rgb = np.full((360, 640, 3), (50, 135, 40), dtype=np.uint8)
        for x in (90, 150, 200, 240):
            rgb[170:190, x:x+8] = (205, 45, 30)
        rgb[135:200, 310:312] = (145, 170, 128)
        rgb[160:164, 309:313] = 235
        self.assertIsNone(detect_pitch(rgb)[1])
        rgb[31:35, 321:325] = 220
        self.assertEqual(detect_pitch(rgb)[1], (323, 33))

class TrackingTests(unittest.TestCase):
    def test_tracking(self):
        from radar import BallTracker
        tracker = BallTracker()
        self.assertIsNone(tracker.observe(0, [(10, 30)]))
        self.assertEqual(tracker.observe(.3, [(30, 30), (400, 30)]), (30, 30))
        self.assertEqual(tracker.direction, "kanan")
        self.assertIsNone(tracker.observe(.6, [(49, 30), (51, 30)]))
        self.assertIsNone(tracker.observe(.7, []))
        self.assertIsNone(tracker.observe(1.3, [(200, 100)]))
        self.assertEqual(tracker.observe(1.6, [(180, 100)]), (180, 100))
        self.assertEqual(tracker.direction, "kiri")

    def test_digits(self):
        from monitor_video import zero_outline
        glyph = np.zeros((14, 9), dtype=np.uint8)
        glyph[1:13,1:8] = 220
        glyph[3:11,3:6] = 0
        self.assertTrue(zero_outline(glyph))
        glyph[5:9,:] = 220
        self.assertFalse(zero_outline(glyph))

    def test_overlay(self):
        from unittest.mock import patch
        from monitor_video import read_stream_scoreboard
        for stacked in (True, False):
            rgb = np.zeros((500,890,3), dtype=np.uint8)
            if stacked:
                rgb[22:36,48:90,1] = 255
            else:
                rgb[44:62,52:260,2] = 80
            with patch("monitor_video._ocr_crop", side_effect=["0-1","50:33","NZL-QAT"]):
                self.assertEqual(read_stream_scoreboard(None,rgb,True), ((0,1),"50:33","NZL vs QAT"))


class TeamTests(unittest.TestCase):
    def test_colours(self):
        from radar import jersey_groups
        rgb = np.full((360,640,3), (48,120,45), dtype=np.uint8)
        for x, color in [(100,(215,220,218)), (200,(65,15,30)), (300,(30,45,150))]:
            rgb[90:106,x-4:x+5] = color
        groups = jersey_groups(rgb, [(100,100),(200,100),(300,100),(400,100)])
        self.assertEqual(groups, {"putih":[(100,100)],"merah":[(200,100)],"biru":[(300,100)],"kuning":[],"hijau":[],"hitam":[]})

    def test_sides_and_cooldown(self):
        from radar import TeamEvents
        for half, kit, target in [(1,"putih","home"), (2,"merah","away")]:
            events = TeamEvents()
            groups = {"putih":[], "merah":[]}
            groups[kit] = [(440,171)]
            for t,x in [(0,440),(.25,490),(.5,530)]:
                events.observe(t, groups, (x,180), (570,180), "NZL vs QAT", half)
            self.assertEqual(events.counts[target], [1,1])
            self.assertEqual(sum(sum(c) for c in events.counts.values()),2)

    def test_ambiguous_and_unknown(self):
        from radar import TeamEvents
        events = TeamEvents()
        for teams in [None,"NZL vs QAT"]:
            for t,x in [(0,440),(.25,490)]:
                events.observe(t, {"putih":[(x,171)], "merah":[(x+1,171)]},
                               (x,180),(570,180),teams,1)
            self.assertEqual(events.counts, {"home":[0,0],"away":[0,0]})

    def test_possession_without_goal(self):
        from radar import TeamEvents
        events = TeamEvents()
        groups = {"putih": [(300,150)], "merah": [(450,150)]}
        for t, ball in [(0,(300,159)), (.3,(330,159)), (1,(360,159)), (2,None)]:
            events.observe(t, groups, ball, None, "NZL vs QAT", 2)
        self.assertEqual(events.samples, {"home":2,"away":0,"unknown":2})
        self.assertIsNone(events.side)
        self.assertFalse(events.observed)
        events.observe(3, groups, (300,159), None, "CZE vs NZL", 2)
        self.assertEqual(events.side, "away")
        self.assertEqual(events.samples["home"], 0)

    def test_posts_and_open_turf(self):
        from radar import goal_posts
        white = np.zeros((360,640), dtype=bool)
        white[80:111,500:502] = True
        white[110:141,535:537] = True
        for x in range(36):
            y = 80 + round(30*x/35)
            white[y:y+2,500+x] = True
        grass = ~white
        self.assertIsNone(goal_posts(white,grass))
        grass[80:150,540:580] = False
        self.assertIsNotNone(goal_posts(white,grass))
        self.assertIsNotNone(goal_posts(white[:,::-1],grass[:,::-1]))


class FootTests(unittest.TestCase):
    def test_only_extend_confirmed_track(self):
        from radar import BallTracker
        tracker = BallTracker()
        self.assertIsNone(tracker.observe(0, [], [(10,50)]))
        tracker.observe(.1, [(10,50)])
        tracker.observe(.2, [(20,50)])
        self.assertIsNone(tracker.observe(.3, [], [(130,50)]))
        self.assertEqual(tracker.observe(.4, [], [(40,50)]), (40,50))
        self.assertTrue(tracker.near_foot)
        self.assertIsNone(tracker.observe(.8, [], [(80,50)]))
        self.assertIsNone(tracker.observe(.9, [], [(90,50)]))

    def test_norway(self):
        from radar import TeamEvents
        events = TeamEvents()
        events.observe(1, {"merah":[(100,150)],"putih":[(180,150)]}, (180,159), None, "NOR vs ENG", 2)
        self.assertEqual(events.side, "away")


class YoloTests(unittest.TestCase):
    def test_overlapping_boxes(self):
        from detektor_yolo import Yolo
        boxes = np.array([[10,15,10,20],[11,15,10,20],[120,60,8,12],[60,42,9,12]],float)
        result = list(Yolo.nms(boxes, np.array([.8,.9,.7,.1]), .25))
        np.testing.assert_array_equal(result, boxes[[1,2]])

    def test_optional_live(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from auto_record import LiveAnalysis
        from detektor_yolo import Yolo
        with TemporaryDirectory() as folder:
            path = Path(folder)/"trial.csv"
            live = LiveAnalysis(path, None, yolo=Yolo())
            live.tesseract = None
            frame = np.full((360,640,3), (50,128,38), dtype=np.uint8)
            live.analyze_frame(frame,0,False)
            live.analyze_frame(frame,.3,False)
            self.assertIn("YOLOv8n", path.read_text(encoding="utf-8"))


class HybridTests(unittest.TestCase):
    def test_player_override_and_ball(self):
        from radar import detect_pitch, BallTracker
        rgb = np.full((360,640,3), (50,135,40), dtype=np.uint8)
        rgb[170:174,200:204] = 230
        players = [(30,85),(120,95),(90,220),(270,180)]
        tracker = BallTracker()
        detect_pitch(rgb,tracker,0,player_points=players)
        actual, ball, _ = detect_pitch(rgb,tracker,.3,player_points=players)
        self.assertEqual(actual, players)
        self.assertEqual(ball, (202,172))

    def test_yellow_and_uncertainty(self):
        from radar import jersey_groups, TeamEvents
        rgb = np.full((360,640,3), (50,135,40), dtype=np.uint8)
        rgb[90:106,95:105] = (230,205,65)
        groups = jersey_groups(rgb,[(100,100)])
        self.assertEqual(groups["kuning"], [(100,100)])
        e = TeamEvents()
        for t,ball in enumerate([(100,109),None,None,None]):
            e.observe(t,groups,ball,None,"GRE vs COL",1)
        self.assertEqual(e.samples, {"home":0,"away":1,"unknown":3})
        self.assertIn("25.0%", e.summary("GRE vs COL"))


class FootballTests(unittest.TestCase):
    def test_weak_detection_and_occlusion(self):
        from radar import BallTracker, fuse_ball_candidates
        tracker = BallTracker()
        weak = [(.17, (102,100))]
        self.assertEqual(fuse_ball_candidates(weak, [], tracker, 0), [])
        tracker.observe(0, [(100,100)])
        matched = fuse_ball_candidates(weak, [], tracker, .2)
        self.assertEqual(tracker.observe(.2, matched), (102,100))
        self.assertIsNone(tracker.observe(.4, []))
        self.assertEqual(fuse_ball_candidates(weak, [], tracker, .9), [])
        self.assertIsNone(tracker.observe(1.1, [(110,100)]))

    def test_agreement_beats_distant_detection(self):
        from radar import fuse_ball_candidates
        self.assertEqual(fuse_ball_candidates([(.8,(200,20)),(.2,(20,21))],[(20,20)]),[(20,21)])

    def test_football_live(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from auto_record import LiveAnalysis
        from detektor_yolo import Football
        with TemporaryDirectory() as folder:
            path = Path(folder)/"football.csv"
            live = LiveAnalysis(path, None, yolo=Football(), football=True)
            live.tesseract = None
            frame = np.full((360,640,3), (50,128,38), dtype=np.uint8)
            live.analyze_frame(frame,0,False)
            live.analyze_frame(frame,.3,False)
            self.assertIn("Football ONNX", path.read_text(encoding="utf-8"))


class GoalApproachTests(unittest.TestCase):
    def test_fast_ball_and_pan(self):
        from radar import GoalApproach
        cue = GoalApproach()
        self.assertIsNone(cue.observe(0, [(.62,(377,134))], (504,118)))
        self.assertEqual(cue.observe(.3, [(.16,(433,131))], (485,137)), (433,131))
        for ball, net in [((347,134),(474,118)), ((433,230),(485,137)), ((433,131),None)]:
            cue = GoalApproach()
            cue.observe(0, [(.62,(377,134))], (504,118))
            self.assertIsNone(cue.observe(.3, [(.16,ball)], net))

    def test_dribble_not_shot(self):
        from radar import TeamEvents
        events = TeamEvents()
        for t,x in [(0,440),(.25,490)]:
            events.observe(t, {"putih":[], "hijau":[(x,171)]}, (x,180),(570,180),"POL vs MEX",2)
        self.assertEqual(events.counts["away"],[1,0])
