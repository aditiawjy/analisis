import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

from ball_check import BallCheck
from ball_tracker import BallTracker
from dashboard import yolo_status
from vision_yolo import dark_kit_votes, dark_red_votes, is_pink, red_or_orange, yellow_or_maroon


class LiveTrackingTests(unittest.TestCase):
    def test_close_up_keeper_is_not_a_ball_search_scene(self):
        from vision_yolo import close_up
        self.assertTrue(close_up(np.array([[320,300,135,170,.9]])))
        self.assertFalse(close_up(np.array([[320,300,22,51,.9]])))

    def test_receiver_after_short_occlusion(self):
        tracker = BallTracker()
        tracker.update([(200,150,.91)],1,(0,0))
        tracker.update([],1.29,(0,0),rows=[(264,136,12,30,.9)],
                       local_search=lambda xy:[(264,150,.9)] if xy[0]>250 else [])
        self.assertTrue(tracker.measured)
        self.assertEqual(tracker.point,(264,150))

    def test_navy_and_charcoal(self):
        for color in [(34,51,105),(51,48,54)]:
            self.assertGreater(dark_kit_votes(np.full((8,6,3),color,np.uint8)),0)
        for color in [(54,115,43),(155,33,42),(215,218,224)]:
            self.assertEqual(dark_kit_votes(np.full((8,6,3),color,np.uint8)),0)

    def test_melted_red_and_white_stripes_are_no_white_shirt(self):
        for color,pink in (((220,185,190),True),((205,216,206),False),((220,221,223),False)):
            shirt = np.full((8,6,3),color,np.uint8)
            masks = {"Putih":np.full((8,6),255,np.uint8),"Merah":np.zeros((8,6),np.uint8)}
            votes = {"Putih":48,"Merah":0}
            self.assertEqual(is_pink(shirt,masks,np.s_[0:8,0:6],votes),pink)
        self.assertFalse(is_pink(shirt,masks,np.s_[0:8,0:6],{"Putih":3,"Merah":20}))

    def test_pale_orange_is_not_red(self):
        for color,orange in (((242,180,130),True),((225,165,118),True),((190,45,50),False),((120,30,34),False),
                             ((150,105,80),False)):        # the last is skin in the shade
            red,found = red_or_orange(np.full((8,6,3),color,np.uint8))
            self.assertEqual(found>3*red,orange,color)
        self.assertEqual(red_or_orange(np.full((8,6,3),(54,115,43),np.uint8)),(0,0))
        self.assertEqual(red_or_orange(np.zeros((0,6,3),np.uint8)),(0,0))

    def test_a_small_yellow_shirt_with_a_brown_rim_is_not_maroon(self):
        """AUS-QAT: far yellow shirts passed for maroon, as their rim melts into the turf."""
        shirt = np.full((8,8,3),(212,165,40),np.uint8)
        shirt[:,:1] = shirt[:,6:] = (128,104,46)
        self.assertGreater(dark_red_votes(shirt,.35),0)         # the rule for maroon alone takes it
        yellow,maroon = yellow_or_maroon(shirt)
        self.assertGreater(yellow,maroon)
        dark = np.full((8,8,3),(92,48,44),np.uint8)
        dark[:,:1] = dark[:,7:] = (128,126,40)                  # lighter turf shines through at the edge
        yellow,maroon = yellow_or_maroon(dark)
        self.assertGreater(maroon,yellow)
        self.assertEqual(yellow_or_maroon(np.full((8,6,3),(120,142,32),np.uint8)),(0,0))
        self.assertEqual(yellow_or_maroon(np.zeros((0,6,3),np.uint8)),(0,0))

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

    def test_interval_menu_needs_clock_and_ends_on_pitch(self):
        from match_patterns import SceneFilter
        from situasi import read
        scene = SceneFilter()
        frame = np.full((360,640,3),32,np.uint8)
        frame[290:330] = 220
        for now in (1,2,3):
            self.assertNotEqual(scene.observe(frame,now,0,1),"Turun minum")
        scene.clock_seen("44:46",3)
        scene.observe(frame,4,0,1)
        self.assertEqual(scene.observe(frame,5,0,1),"Turun minum")
        self.assertEqual(read(NS(paused=scene.reason),5).title,"TURUN MINUM")
        frame[:] = (50,140,40)
        self.assertFalse(scene.observe(frame,6,0,1))

    def test_pass_with_one_unseen_frame(self):
        from possession_tracker import PossessionTracker, Sample
        for reason,expected in (("Tidak diketahui",True),("Diperebutkan",False)):
            tracker = PossessionTracker()
            tracker.record(Sample(1,.1,True,True,0,absolute=10,lateral=25,identity=11,x=10))
            left = Sample(1.1,.1,True,True,reason="Bola bebas",absolute=12,lateral=25)
            gap = Sample(1.2,.1,reason=reason)
            right = Sample(1.3,.1,True,True,reason="Bola bebas",absolute=16,lateral=25)
            for item in (left,gap,right):
                tracker.record(item)
            end = Sample(1.4,.1,True,True,0,absolute=18,lateral=25,identity=22,x=18)
            tracker.confirm_pass(end,1)
            self.assertEqual(end.passed,expected)
            self.assertEqual(gap.owner,-1)
            self.assertEqual(left.owner,0 if expected else -1)
            self.assertEqual(right.owner,left.owner)

    def test_distinct_nearby_players_keep_boxes(self):
        from player_tracker import MarkerTracker, Marker
        tracker = MarkerTracker()
        body = NS(ids={(112,120):2},sizes={})
        tracker.boxes[0] = [Marker(100,120,0,identity=1),Marker(112,120,0,identity=2)]
        tracker._correct(0,[(112,120)],{},.2,body)
        self.assertEqual({m.identity for m in tracker.boxes[0]},{1,2})
        tracker._correct(0,[(112,120)],{},.5,body)
        self.assertEqual(len(tracker.boxes[0]),1)

    def test_scheduled_analysis(self):
        from monitor_video import LiveCadence
        from match_patterns import ANALYSIS_INTERVAL
        self.assertEqual(ANALYSIS_INTERVAL,.1)
        self.assertEqual(LiveCadence().delay(0,.065),35)

    def test_feet_search_includes_last_player(self):
        image = np.full((360,640,3),(45,114,46),np.uint8)
        rows = [(x,150,14,36,.8) for x in (100,200,300)]
        for x,*_ in rows:
            for dx in (-8,8):
                cv2.circle(image,(x+dx,166),2,(230,230,230),-1)
        check = BallCheck.__new__(BallCheck)
        check.scores = lambda source,spots:[1 if x>280 else -1 for x,y in spots]
        self.assertTrue(check.at_feet(image,rows,limit=3))

    def test_proximity_label_does_not_credit_control(self):
        from dashboard import Dashboard
        from possession_tracker import Sample
        sample = Sample(1,.1,True,False)
        tracker = NS(teams=("Gelap","Kuning"),body=NS(ball=NS(measured=True,confidence=.9)))
        p = NS(paused="",tracker=tracker,last=1,possession=NS(history=[sample]),ball_touch=lambda:0)
        board = NS(patterns=p,named=lambda team:team)
        self.assertIn("belum pasti",Dashboard.ball_line(board))
        self.assertEqual(sample.owner,-1)
        sample.reason = "Diperebutkan"
        self.assertEqual(Dashboard.ball_line(board),"Diperebutkan")

    def test_unmapped_control_requires_same_player_and_stops_on_cut(self):
        from possession_tracker import PossessionTracker
        p = PossessionTracker()
        ball = NS(measured=True,confidence=.9,point=(100,110))
        body = NS(ball=ball,shift=(0,0),pitch=NS(view=None),
                  sizes={(100,100):(12,22),(180,100):(12,22)},ids={(100,100):5})
        t = NS(body=body,teams=("A","B"),visible=[[(100,100)],[(180,100)]],
               tracks=(),screen_speeds=[],orientation=NS(manual=True),direction=1,ground_tracks={})
        for time,identity,expected in [(1,5,-1),(1.1,6,-1),(1.2,6,0),(1.3,6,-1)]:
            body.ids[100,100] = identity
            p.observe(t,time,.1,time==1.3)
            self.assertEqual(p.history[-1].screen_owner,expected)
            self.assertEqual(p.history[-1].owner,-1)

    def test_refine_off_center_ball(self):
        image = np.full((360,640,3),(54,115,43),np.uint8)
        cv2.circle(image,(200,150),2,(175,175,175),-1)
        check = BallCheck.__new__(BallCheck)
        check.scores = lambda source,spots:[.7 if (x,y)==(201,150) else .1 for x,y in spots]
        self.assertEqual(check.near_track(image,(200,150)),[(201,150,.81)])

    def test_half_hidden_ball_is_kept_only_where_it_is_expected(self):
        image = np.full((360,640,3),(54,115,43),np.uint8)
        cv2.circle(image,(200,150),2,(175,175,175),-1)
        check = BallCheck.__new__(BallCheck)
        check.scores = lambda source,spots:[0.]*len(spots)
        self.assertEqual(check.near_track(image,(203,151)),[(200,150,.81)])
        self.assertEqual(check.sweep(image),[])                         # elsewhere it has to be clear
        self.assertEqual(check.at_feet(image,[(200,138,12,26,.9)]),[])
        check.scores = lambda source,spots:[-.2]*len(spots)
        self.assertEqual(check.near_track(image,(203,151)),[])

    def test_clear_ball_goes_before_a_half_hidden_one(self):
        image = np.full((360,640,3),(54,115,43),np.uint8)
        cv2.circle(image,(200,150),2,(175,175,175),-1)
        cv2.circle(image,(214,150),2,(175,175,175),-1)
        check = BallCheck.__new__(BallCheck)
        check.scores = lambda source,spots:[.5 if x>207 else 0. for x,y in spots]
        self.assertEqual(check.near_track(image,(200,150)),[(214,150,.82)])

    def test_far_touchline_player_requires_turf(self):
        from vision_yolo import people
        image = np.full((360,640,3),(54,115,43),np.uint8)
        image[:89] = (90,90,90)
        engine = Mock()
        output = np.zeros((1,84,1),np.float32)
        output[0,:5,0] = (320,228,7,14,.75)
        engine.run.return_value = [output]
        self.assertEqual(len(people(image,engine)),1)
        image[:110] = (90,90,90)
        self.assertFalse(people(image,engine))

    def test_lying_player_is_reported_apart(self):
        from vision_yolo import people
        image = np.full((360,640,3),(54,115,43),np.uint8)
        engine,lying = Mock(),[]
        output = np.zeros((1,84,2),np.float32)
        output[0,:5,0] = (120,340,27,17,.2)
        output[0,:5,1] = (320,340,14,32,.7)
        engine.run.return_value = [output]
        self.assertEqual([round(r[0]) for r in people(image,engine,lying=lying)],[320])
        self.assertEqual([(round(r[0]),round(r[1])) for r in lying],[(120,200)])

    def test_the_taker_of_a_corner_behind_the_line_is_reported_apart(self):
        """CHE-LEI, 55:52: he waits on the blue track, half behind the name plate."""
        from vision_yolo import people
        image = np.full((360,640,3),(54,115,43),np.uint8)
        image[318:] = (75,105,175)
        engine,low = Mock(),[]
        output = np.zeros((1,84,3),np.float32)
        output[0,:5,0] = (148,471,17,48,.6)
        output[0,:5,1] = (320,340,14,32,.7)
        output[0,:5,2] = (500,471,17,48,.2)
        engine.run.return_value = [output]
        self.assertEqual([round(r[0]) for r in people(image,engine,low=low)],[320])
        self.assertEqual([(round(r[0]),round(r[1])) for r in low],[(148,331)])

    def test_dark_stripes_do_not_merge_blue_opponent_or_white_shirt(self):
        from vision_yolo import striped_kit
        patch = np.full((10,8,3),(29,32,92),np.uint8)
        self.assertIsNone(striped_kit(patch,("Merah","Putih")))
        patch[:,::3] = (124,32,57)
        self.assertEqual(striped_kit(patch,("Merah","Putih")),"Merah")
        self.assertIsNone(striped_kit(patch,("Merah","Biru")))
        patch[:5] = 221
        self.assertIsNone(striped_kit(patch,("Merah","Putih")))

    def test_measured_ball_replaces_prediction_without_lag(self):
        from dashboard import BallOverlay
        overlay = BallOverlay()
        overlay.position((100,80),1)
        self.assertEqual(overlay.position((109,80),1.1,True),(109,80))
        self.assertEqual(overlay.position((111,83),1.2,True),(111,83))

    def test_receiver_outside_first_patch_requires_measurement(self):
        tracker = BallTracker()
        tracker.update([(200,150,.91)],1,(0,0))
        def search(center):
            return [(233,150,.89)] if center[0]>225 else []
        tracker.update([],1.15,(0,0),rows=[(233,136,12,30,.9)],local_search=search)
        self.assertTrue(tracker.measured)
        self.assertEqual(tracker.point,(233,150))

    def test_first_unmapped_frame_can_keep_estimate_not_confirmed_control(self):
        from possession_tracker import PossessionTracker
        p = PossessionTracker()
        ball = NS(measured=True,confidence=.95,point=(100,110))
        body = NS(ball=ball,shift=(0,0),pitch=NS(view=NS(ground=lambda x,y:(x/2,30))),
                  sizes={(100,100):(12,22),(180,100):(12,22)},ids={(100,100):5})
        t = NS(body=body,teams=("A","B"),visible=[[(100,100)],[(180,100)]],
               tracks=(),screen_speeds=[],orientation=NS(manual=True),direction=1,ground_tracks={},
               feet=lambda:[(0,100,110.12),(1,180,110.12)],formation=lambda *_:None)
        p.observe(t,1,.1,False)
        body.pitch.view = None
        p.observe(t,1.1,.1,False)
        self.assertEqual(p.history[-1].screen_owner,0)
        self.assertEqual(p.history[-1].owner,-1)
