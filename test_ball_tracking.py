import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ball_tracker import BallTracker, candidates, tile_candidates
from dashboard import BallOverlay
from match_patterns import MatchPatterns
from pitch_mapper import PitchMapper, Projection, anchor, territory
from player_tracker import Movement
from possession_tracker import PossessionTracker, Sample, defensive_shape
from vision_yolo import BodyTracker


class VisionTests(unittest.TestCase):
    def test_display_estimate_expires_and_clears_on_break(self):
        from dashboard import CountDisplay
        d = CountDisplay()
        value = object()
        self.assertEqual(d.resolve(value,1,0,True),(value,False))
        self.assertEqual(d.resolve(None,1,.4,True),(value,True))
        self.assertEqual(d.resolve(None,1,.56,True),(None,False))
        d.resolve(value,1,1,True)
        self.assertEqual(d.resolve(None,2,1.1,True),(None,False))
        d.resolve(value,2,2,True)
        self.assertEqual(d.resolve(None,2,2.1,False),(None,False))
        self.assertEqual(d.resolve(None,2,2.2,True),(None,False))

    def test_nearby_team_ambiguous_if_opponent_close(self):
        from possession_tracker import nearby_team
        points = [(0,280,140),(1,320,140)]
        sizes = {(280,140):30,(320,140):30}
        self.assertEqual(nearby_team((290,155),points,sizes),0)
        self.assertIsNone(nearby_team((300,155),points,sizes))

    def test_zoom_verifies_candidate_near_foot(self):
        b = BallTracker()
        search = Mock(return_value=[(300,155,.99)])
        b.update([(299,154,.74)],1,None,search,rows=[(284,144,19,25,.9)])
        search.assert_called_once_with(299)
        self.assertTrue(b.corroborated)
        b.update([],1.2,(0,0))
        self.assertFalse(b.corroborated)

    def test_split_goal_area_line(self):
        from vision_yolo import goal_keeper
        rgb = np.full((360,640,3),(75,140,55),np.uint8)
        lines = np.array([[463,155,496,210],[497,212,559,318],
                          [490,155,549,153],[301,330,283,134]],np.float32)
        with patch("vision_yolo.cv2.createLineSegmentDetector") as detector:
            detector.return_value.detect.return_value = (lines,)
            self.assertEqual(goal_keeper(rgb,[(558,176,17,34,.85)]),(1,558,176))

    def test_large_player_boot_does_not_start_track(self):
        b = BallTracker()
        b.update([(146,304,.74)],1,None,rows=[(137,289,18,42,.9)])
        self.assertIsNone(b.point)
        self.assertEqual(b.rejected[0][2],"Sepatu")

    def test_strong_jump_cancels_weak_continuation(self):
        b = BallTracker()
        b.update([(100,180,.94)],1,None)
        b.update([(105,180,.65),(410,130,.95)],1.2,(0,0))
        self.assertTrue(b.discontinuity)
        self.assertFalse(b.measured)
        self.assertIsNone(b.point)
        b.update([(415,130,.95)],1.4,(0,0))
        self.assertEqual(list(b.trail),[(415,130)])

    def test_impossible_displacement_clears_possession(self):
        p = PossessionTracker()
        p.control = Sample(1,.2,True,True,0,x=10,zone=1)
        p.last_ball = (1,10,34)
        s = Sample(1.2,.2,True,True)
        p.assign(s,(60,34),[(0,90,180,(60,34))],1)
        self.assertIsNone(p.control)
        self.assertEqual(s.owner,-1)
        self.assertEqual(s.reason,"Lintasan terputus")

    def test_map_survives_short_pan_but_expires(self):
        mapper = PitchMapper()
        mapper.lock(Projection(300,180,0,15,52.5,34),0)
        rgb = np.zeros((360,640,3),np.uint8)
        with patch("pitch_mapper.anchor",return_value=None):
            for i in range(1,11):
                mapper.update(rgb,i*.2,(5,0))
            self.assertEqual(mapper.view.x,350)
            mapper.update(rgb,2.6,(5,0))
            self.assertIsNone(mapper.view)

    def test_airborne_candidate_cannot_supply_ground_position(self):
        rgb = np.full((360,640,3),(70,150,60),np.uint8)
        view = Projection(120,280,-.35,21.46,52.5,34)
        b = BallTracker()
        b.update([(379,58,.76)],1,None,rgb=rgb,view=view)
        b.update([(381,58,.76)],1.2,(0,0),rgb=rgb,view=view)
        self.assertTrue(b.measured)
        self.assertIsNone(view.ground(*b.point))

    def test_penalty_mark_and_boot_do_not_beat_ball(self):
        rgb = np.full((360,640,3),(80,150,65),np.uint8)
        cv2.circle(rgb,(220,230),3,(160,185,160),-1)
        b = BallTracker()
        b.update([(220,230,.99),(300,190,.6),(310,198,.85)],1,None,rgb=rgb,
                 rows=[(300,178,14,30,.8)])
        self.assertEqual(b.point,(310,198))
        self.assertEqual({r[2] for r in b.rejected},{"Sepatu","Marka tanpa bayangan"})

    def test_weak_first_candidate_triggers_tile_check(self):
        b = BallTracker()
        search = Mock(return_value=[(110,120,.92)])
        b.update([(100,120,.66)],1,None,search)
        search.assert_called_once_with(None)
        self.assertTrue(b.measured)
        self.assertEqual(b.point,(110,120))

    def test_preview_smooths_only_small_steps_and_clears_missing_ball(self):
        overlay = BallOverlay()
        self.assertEqual(overlay.position((100,80),0),(100,80))
        point = overlay.position((105,80),.2)
        self.assertTrue(100<point[0]<105)
        self.assertEqual(overlay.position((105,80),.2),point)
        self.assertEqual(overlay.position((150,90),.4),(150,90))
        self.assertIsNone(overlay.position(None,.6))
        self.assertEqual(overlay.position((152,91),.8),(152,91))

    def test_spot_under_pan_and_real_ball_at_same_position(self):
        for field_x in (11,94,52.5):
            ball = BallTracker()
            for i in range(5):
                x = 300+12*i
                frame = np.full((360,640,3),(55,140,45),np.uint8)
                cv2.circle(frame,(x,180),3,(225,225,225),-1)
                view = Projection(x,180,0,15,field_x,34)
                ball.update([(x,180,.99)],i*.2,(12,0),rgb=frame,view=view)
                self.assertFalse(ball.measured)
                self.assertIn("Titik",ball.rejected[0][2])
            frame[184:186,x-2:x+3] = 35
            ball.update([(x,180,.94)],1,(0,0),rgb=frame,view=view)
            self.assertTrue(ball.measured)

    def test_outside_candidates_cannot_block_search_or_reenter_via_flow(self):
        frame = np.full((360,640,3),(55,140,45),np.uint8)
        view = Projection(200,180,0,15,0,34)
        ball = BallTracker()
        search = Mock(return_value=[(155,180,.99),(225,180,.86)])
        ball.update([(175,180,.98)],0,None,search,frame,view=view)
        self.assertEqual(ball.point,(225,180))
        self.assertEqual(len(ball.rejected),2)
        with patch("ball_tracker.local_flow",return_value=(195,180,.9)):
            ball.update([],.2,(0,0),rgb=frame,view=view)
        self.assertFalse(ball.measured)
        self.assertEqual(ball.rejected[0][2],"Luar lapangan")
        ball.update([],.4,(-40,0),rgb=frame,view=view)
        self.assertIsNone(ball.point)

    def test_arc_ads_and_unrealistic_jump(self):
        frame = np.full((360,640,3),(55,140,45),np.uint8)
        frame[:,:100] = 90
        cv2.circle(frame,(60,180),3,(240,240,240),-1)
        cv2.ellipse(frame,(320,180),(70,40),0,210,330,(220,220,220),2)
        ball = BallTracker()
        ball.update([(60,180,.99),(320,140,.98),(170,180,.88)],0,None,rgb=frame)
        self.assertEqual(ball.point,(170,180))
        self.assertEqual({r for _,_,r in ball.rejected},{"Luar rumput","Garis lapangan"})
        ball.update([(550,180,.99)],.2,(0,0),rgb=frame)
        self.assertFalse(ball.measured)
        self.assertEqual(ball.rejected[0][2],"Lintasan tidak wajar")

    def test_flat_static_mark_without_projection_disappears_after_pan(self):
        ball = BallTracker()
        for i in range(4):
            frame = np.full((360,640,3),(55,140,45),np.uint8)
            x = 120+8*i
            cv2.circle(frame,(x,150),2,(240,240,240),-1)
            ball.update([(x,150,.95)],i*.2,(8,0),rgb=frame)
        self.assertFalse(ball.measured)
        self.assertIsNone(ball.point)
        self.assertEqual(ball.rejected[0][2],"Objek statis")

    def test_local_flow_recovers_one_frame_without_extra_inference(self):
        frame = np.full((360,640,3),(55,140,45),np.uint8)
        cv2.circle(frame,(180,160),3,(225,225,225),-1)
        ball = BallTracker()
        search = Mock(return_value=[])
        ball.update([(180,160,.94)],0,None,search,frame)
        ball.update([],.2,(4,0),search,np.roll(frame,4,axis=1))
        self.assertEqual(ball.method,"Optical Flow")
        self.assertAlmostEqual(ball.point[0],184,delta=.5)
        search.assert_not_called()
        ball.update([],.4,(0,0),search,frame)
        self.assertFalse(ball.measured)
        search.assert_called_once()

    def test_flow_failure_preserves_normal_detection(self):
        frame = np.full((360,640,3),(55,140,45),np.uint8)
        cv2.circle(frame,(200,150),3,(225,225,225),-1)
        ball = BallTracker()
        ball.update([(200,150,.9)],0,None,rgb=frame)
        with patch("ball_tracker.local_flow",side_effect=cv2.error("test")):
            ball.update([],.2,(0,0),lambda center:[(202,151,.86)],frame)
        self.assertEqual(ball.point,(202,151))
        self.assertTrue(ball.measured)

    def test_optional_inference_rate_limit_survives_cuts_and_errors(self):
        body = BodyTracker()
        with patch("vision_yolo.tile_candidates",return_value=[]) as tile:
            for t in (0,.2,.4,.5,.6,.9):
                body.search_tile(None,[],None,t)
                body.reset()
            self.assertEqual(tile.call_count,2)
            tile.side_effect = RuntimeError("test")
            self.assertFalse(body.search_tile(None,[],None,1.))
            tile.side_effect = None
            body.search_tile(None,[],None,2.)
            self.assertEqual(tile.call_count,3)
            body.search_tile(None,[],None,6.)
            self.assertEqual(body.tile_delay,.5)

    def test_tile_coordinate_conversion_and_false_positives(self):
        rgb = np.full((720,1280,3),(55,140,45),np.uint8)
        rgb[356:365,956:965] = 222
        engine = Mock()
        raw = np.zeros((1,84,1),np.float32)
        raw[0,:4,0] = (320,320,9,9)
        raw[0,36,0] = .7
        engine.run.return_value = [raw]
        self.assertEqual(list(tile_candidates(rgb,engine,[],480)),[(480.,180.,.99)])
        self.assertFalse(list(tile_candidates(rgb,engine,[(480,180,16,28,.8)],480)))
        rgb[:,959:961] = 222
        self.assertFalse(list(tile_candidates(rgb,engine,[],480)))

    def test_adaptive_search_reacquires_without_connecting_tracks(self):
        ball = BallTracker()
        search = Mock(return_value=[(510,180,.91)])
        ball.update([(100,180,.92)],0,None,search)
        ball.update([(105,180,.65)],.2,(5,0),search)
        search.assert_not_called()
        ball.update([],.4,(0,0),search)
        self.assertFalse(ball.measured)
        ball.update([],.6,(0,0),search)
        self.assertEqual(list(ball.trail),[(510,180)])
        self.assertTrue(ball.measured)

    def test_penalty_corner_translation(self):
        for pan in (-80,0,80):
            gray = np.full((360,640),110,"uint8")
            cv2.line(gray,(280+pan,100),(290+pan,345),210,2)
            self.assertIsNone(anchor(gray))
            cv2.line(gray,(280+pan,100),(520+pan,100),210,2)
            view = anchor(gray)
            self.assertAlmostEqual(view.ground(284+pan,200)[0],88.5,delta=.3)

    def test_hud_ignored_and_prediction_expires(self):
        rgb = np.full((360,640,3),(55,140,45),np.uint8)
        rgb[330:335,610:615] = rgb[180:185,200:205] = 220
        rgb[185:188,200:205] = 45
        options = list(candidates(rgb,[],np.zeros((0,84))))
        self.assertEqual(len(options),1)
        ball = BallTracker()
        ball.update(options,0,None)
        ball.update(options,.2,(0,0))
        self.assertTrue(ball.measured)
        ball.update([],.4,(24,0))
        self.assertFalse(ball.measured)
        self.assertAlmostEqual(ball.point[0],226)
        ball.update([],.8,(0,0))
        self.assertIsNone(ball.point)

    def test_projection_follows_pan_and_invalidates_on_cut(self):
        rgb = np.zeros((360,640,3),np.uint8)
        view = Projection(320,180,.15,17,52.5,34)
        mapper = PitchMapper()
        with patch("pitch_mapper.anchor",side_effect=[view,None,None]):
            mapper.update(rgb,0,None)
            pt = view.ground(470,240)
            mapper.update(rgb,.2,(-70,12))
            self.assertEqual(mapper.view.ground(400,252),pt)
            mapper.update(rgb,.4,None)
            self.assertIsNone(mapper.view)


class TerritoryTests(unittest.TestCase):
    def test_loose_ball_can_describe_territory_but_not_pressure(self):
        for direction in (1,-1):
            p = MatchPatterns()
            p.configure_sides("Merah","Putih","Kiri" if direction==1 else "Kanan")
            movement = Movement((5,5),(3,0),(0,2),(0,1),40,7,True)
            for i in range(151):
                t = i/5
                p.samples.append((t,.2,movement))
                x = 85 if t>10 else 50
                p.possession.record(Sample(t,.2,True,True,absolute=x if direction==1 else 105-x,
                                           lateral=30,direction=direction,defense="Rapat" if t>10 else ""))
            data = p.metrics(30)
            self.assertEqual(data["wilayah_b_pct"],66.7)
            self.assertEqual(data["pertahanan_b"],"Rapat")
            self.assertGreater(data["momentum_a"],data["momentum_b"])
            self.assertEqual(data["status_bola"],"Data kurang")
            self.assertIn("pertahanan lawan",data["kesimpulan"])
            self.assertNotIn("Tekanan",p.territory_text())
            self.assertNotIn("momentum_a",p.metrics(120))

    def test_territory_time_weighted_and_no_guessing_direction(self):
        p = PossessionTracker()
        for i in range(100):
            p.record(Sample(i*.1+.1,.1,True,True,absolute=15,lateral=30))
        for i in range(80):
            p.record(Sample(10+(i+1)*.25,.25,True,True,absolute=85,lateral=30))
        d = p.metrics(30,30,(),False)
        self.assertEqual(d["kanan_pct"],66.7)
        self.assertNotIn("wilayah_a_pct",d)
        self.assertNotIn("kiri_pct",p.metrics(120,30,(),False))

    def test_defense_only_from_visible_players_in_the_same_third(self):
        defenders = [(0,0,0,(10,y)) for y in (12,22,40)]
        opponents = [(1,0,0,(20,y)) for y in (15,20,25,30)]
        self.assertEqual(defensive_shape(defenders+opponents,0,1),"Kalah jumlah")
        self.assertEqual(defensive_shape(defenders+opponents[:1],0,1),"Indikasi celah")
        self.assertEqual(defensive_shape(defenders+opponents,1,-1),"")
        self.assertEqual(defensive_shape(defenders,0,1),"")

    def test_seven_areas_in_both_directions(self):
        for zone,x in enumerate((10,21,30,50,75,84,95),1):
            for sign,u in ((1,x),(-1,105-x)):
                self.assertEqual(territory(u,34,sign)["area_kita"],zone)
        self.assertEqual(territory(1,0,1)["area_kita"],3)
        self.assertEqual(territory(104,68,1)["area_kita"],5)
        self.assertEqual(territory(16.5,34,1)["area_kita"],1)
        self.assertEqual(territory(88.5,34,1)["area_kita"],7)
        self.assertFalse(territory(110,34,1))

    def test_same_location_after_turnover_and_loss_of_control(self):
        p = PossessionTracker(1)
        for i,owner in enumerate((0,1,-1)):
            p.record(Sample(i*.2,.2,True,True,owner,absolute=94,lateral=34))
            data = p.metrics(30,i*.2,("Merah","Putih"),False)
            self.assertEqual(data["lokasi_bola"],"Dalam kotak lawan")
            self.assertEqual(data["jarak_gawang_lawan_m"],11)
            self.assertEqual(data.get("situasi_area"),("Peluang kita","Penguasaan lawan",None)[i])
            self.assertEqual(data["status_bola"],"Data kurang")
        p.record(Sample(.6,.2))
        self.assertNotIn("area_kita",p.metrics(30,.6,("Merah","Putih"),True))

    def test_side_swap_reset_and_unlock(self):
        p = MatchPatterns()
        p.configure_sides("Putih","Merah","Kanan")
        for expected in (7,1):
            p.possession.record(Sample(1,.2,True,True,absolute=9,lateral=34))
            data = p.possession.metrics(30,1,p.tracker.teams,False)
            self.assertEqual(data["area_kita"],expected)
            self.assertEqual(data["tim_kita"],"Putih")
            if expected==7:
                p.swap()
                self.assertFalse(p.possession.history)
        p.reset_stats()
        self.assertEqual(p.tracker.teams,("Putih","Merah"))
        self.assertTrue(p.tracker.orientation.manual)
        self.assertEqual(p.possession.our_direction,1)
        p.reset(keep_tempo=True)
        self.assertIsNone(p.possession.our_direction)


class TacticalTests(unittest.TestCase):
    def test_first_touch_needs_isolation_identity_and_confidence(self):
        for confidence,opponent,identity,owner in ((.9,60,12,0),(.5,60,12,-1),
                                                   (.9,51,12,-1),(.9,60,None,-1)):
            p = PossessionTracker()
            p.last_ball = (0,50,30)
            sample = Sample(.2,.2,True,True,confidence=confidence)
            players = [(0,100,120,(50.1,30)),(1,150,140,(opponent,30))]
            p.assign(sample,(50,30),players,1,{(100,120):identity})
            self.assertEqual(sample.owner,owner)

    def test_dribble_extension_requires_same_identity_and_matching_offset(self):
        for identity,offset,expected in ((11,2.45,0),(12,2.45,-1),(11,-2.45,-1),(11,3,-1)):
            p = PossessionTracker()
            p.record(Sample(.2,.2,True,True,0,identity=11,foot_offset=(1.8,0)))
            s = Sample(.4,.2,True,True)
            players = [(0,100,100,(50-offset,34)),(1,300,100,(60,34))]
            p.assign(s,(50,34),players,1,{(100,100):identity})
            self.assertEqual(s.owner,expected)

    def setUp(self):
        self.p = PossessionTracker()

    def add(self,x,i=0,support=3,defenders=2):
        t = len(self.p.history)/5
        self.p.record(Sample(t,.2,True,True,i,x=x,zone=1 if x<35 else 2 if x<70 else 3,
                             box=x>=88.5,support=support,defenders=defenders))

    def result(self):
        return self.p.metrics(10,self.p.history[-1].time,("Merah","Biru"),True)

    def test_only_observed_pass_between_teammates_bridges_control(self):
        for reason,seen,receiver,team,y,ok in (
                ("Bola bebas",True,22,0,30,True),
                ("Bola bebas",False,22,0,30,False),
                ("Diperebutkan",True,22,0,30,False),
                ("Bola bebas",True,11,0,30,False),
                ("Bola bebas",True,22,1,30,False),
                ("Bola bebas",True,22,0,40,False)):
            with self.subTest(reason=reason,receiver=receiver,seen=seen,team=team,y=y):
                p = PossessionTracker()
                p.record(Sample(.2,.2,True,True,0,absolute=10,lateral=30,identity=11,x=10))
                mid = Sample(.4,.2,seen,True,reason=reason,absolute=14,lateral=y)
                p.record(mid)
                end = Sample(.6,.2,True,True,team,absolute=18,lateral=30,identity=receiver,x=18)
                p.confirm_pass(end,1)
                p.record(end)
                self.assertEqual(end.passed,ok)
                self.assertEqual(mid.owner,0 if ok else -1)
                before = p.metrics(1,.4,("A","B"),True)
                self.assertEqual(before["penguasaan_valid_pct"],20)
                after = p.metrics(1,.6,("A","B"),True)
                self.assertEqual(after["kontrol_langsung_pct"],40)
                self.assertEqual(after["penguasaan_valid_pct"],60 if ok else 40)
                self.assertEqual(after["operan_a"],int(ok))

    def test_pressure_requires_progress_support_and_defenders(self):
        for support,defenders,expected in ((3,2,"Tekanan Merah"),(2,2,"Sedang"),(3,1,"Sedang")):
            self.p = PossessionTracker()
            for i in range(51):
                self.add(67+i*.46,support=support,defenders=defenders)
            self.assertEqual(self.result()["status_bola"],expected)
            self.assertEqual(self.result()["masuk_kotak_a"],1)
        self.add(67)
        self.assertEqual(self.result()["status_bola"],"Build Up")
        self.add(23)
        self.assertEqual(self.result()["status_bola"],"Possession")
        self.p.record(Sample(10.6,.2))
        self.assertEqual(self.result()["status_bola"],"Data kurang")

    def test_sideways_and_back_passes(self):
        for i in range(51):
            self.add(21+i%3)
        self.assertEqual(self.result()["status_bola"],"Possession")
        for i in range(51):
            self.add(76)
        self.assertEqual(self.result()["status_bola"],"Tertutup")
        self.assertEqual(self.result()["tekanan_d_a"],0)

    def test_boundary_jitter_is_not_repeated_pressure(self):
        self.add(65)
        for i in range(50):
            self.add(69.8 if i%2 else 70.2)
        self.assertEqual(self.result()["masuk_z3_a"],1)
        self.assertEqual(self.result()["tekanan_d_a"],0)

    def test_counter_then_alternating_entries(self):
        for i in range(12):
            self.add(50)
        for team in (1,0,1):
            for j in range(13):
                self.add(48+j*2,team)
        data = self.result()
        self.assertEqual(data["serangan_balik_b"],2)
        self.assertEqual(data["masuk_z3_b"],2)
        self.assertEqual(data["status_bola"],"Terbuka")

    def test_mirror_and_contested_ball(self):
        players = [(0,400,160,(80,33)),(1,500,160,(90,33))]
        for i in range(2):
            s = Sample(i*.2,.2)
            self.p.assign(s,(80,33),players,-1)
        self.assertEqual((s.owner,s.zone,s.x),(0,1,25))
        s = Sample(.4,.2)
        self.p.assign(s,(80,33),players+[(1,402,160,(80.5,33))],-1)
        self.assertEqual((s.owner,s.reason),(-1,"Diperebutkan"))


class OutlineSpotTests(unittest.TestCase):
    def test_skewed_outline_spot_needs_a_shadow(self):
        import numpy as np
        from ball_tracker import BallTracker

        class Outline:
            def ground(self, x, y):
                return 11.2, 37.4

        rgb = np.full((360, 640, 3), (40, 120, 40), np.uint8)
        rgb[198:203, 298:303] = 230
        ball = BallTracker()
        ball.update([(300, 200, .9)], 1., (0, 0), rgb=rgb, outline=Outline())
        self.assertIsNone(ball.point)
        self.assertEqual(ball.rejected[0][2], "Titik penalti")
        rgb[203:207, 297:304] = (20, 60, 20)  # bayangan bola asli
        ball.update([(300, 200, .9)], 1.1, (0, 0), rgb=rgb, outline=Outline())
        self.assertEqual(ball.point, (300, 200))


class StaleViewTests(unittest.TestCase):
    def test_old_projection_cannot_create_an_entry(self):
        from types import SimpleNamespace as NS
        from ball_tracker import BallEntries
        view = NS(field_x=88.5, ground=lambda x, y: (x, y))
        ball = NS(measured=True, method="Deteksi", point=(87, 34), discontinuity=False)
        pitch = NS(view=view, outline=None, seen=10.0)
        body = NS(pitch=pitch, ball=ball, shift=(0, 0))
        tracker = NS(body=body, teams=("A", "B"), direction=1,
                     orientation=NS(manual=True, confirmed=False, conflict=False))
        for seen, expected in ((10.0, 0), (10.7, 1)):
            entries = BallEntries()
            pitch.seen = seen
            for now, x in ((10.7, 87), (11.0, 90)):
                ball.point = (x, 34)
                entries.observe(tracker, now)
            self.assertEqual(len(entries.events), expected)


class CrossTests(unittest.TestCase):
    def count(self, xs, shift=(0, 0)):
        from types import SimpleNamespace as NS
        from ball_tracker import BallEntries
        view = NS(side=-1, corners=[(400, 100), (100, 100), (50, 330), (400, 330)],
                  ground=lambda x, y: (x/10, y/10))
        entries = BallEntries()
        hits = [entries.check_cross(NS(airborne=[(x, 150, False)]), view, i*.2, "s", shift)
                for i, x in enumerate(xs)]
        return sum(hit is not None for hit in hits)

    def test_flight_from_the_front_line_counts(self):
        self.assertEqual(self.count((370, 335, 300)), 1)

    def test_still_mark_outward_ball_and_deep_pass_do_not(self):
        self.assertEqual(self.count((300, 300, 300)), 0)
        self.assertEqual(self.count((300, 335, 370)), 0)
        self.assertEqual(self.count((200, 165, 130)), 0)
        self.assertEqual(self.count((370, 335, 300), shift=(-35, 0)), 0)


if __name__ == "__main__":
    unittest.main()
