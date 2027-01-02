import csv
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from match_patterns import MatchPatterns, SceneFilter, minute_summary
from monitor_video import (AnalysisLogger, MatchAnalyzer, ReportClock, ScoreTracker, TempoTracker,
                           estimate_camera_and_player_motion, update_analysis_labels)
from pitch_mapper import Projection
from situasi import openness_text
from player_tracker import Marker, Movement, PlayerTracker, pair_tracks, shirt_masks
from possession_tracker import Sample
from vision_yolo import OfficialFilter


class OutlineTests(unittest.TestCase):
    def test_cropped_boxes_and_preview(self):
        import cv2
        from pitch_mapper import PitchMapper
        from dashboard import draw_penalty
        for side in (-1,1):
            rgb = np.full((360,640,3),(76,145,48),np.uint8)
            cv2.line(rgb,(300,80),(300,355),(165,176,155),2)
            cv2.line(rgb,(300,80),(300+side*220,80),(165,176,155),2)
            mapper = PitchMapper()
            mapper.update(rgb,1,None)
            self.assertEqual(mapper.outline.side,side)
            p = MatchPatterns()
            p.tracker.body = Mock(pitch=mapper)
            p.last = 1
            frame = rgb.copy()
            draw_penalty(frame,p,1)
            self.assertTrue(np.any(frame[150:230,295:305]!=rgb[150:230,295:305]))
            x = mapper.outline.corners[0,0]
            blank = np.full_like(rgb,90)
            mapper.update(blank,1.2,(10,0))
            self.assertAlmostEqual(mapper.outline.corners[0,0],x+10)
            mapper.update(blank,1.8,(10,0))
            self.assertIsNone(mapper.outline)
            mapper.update(rgb,2,None)
            mapper.update(blank,2.1,None)
            self.assertIsNone(mapper.outline)
            # Kept a little longer only while the front line is still visible.
            partial = np.full((360,640,3),(76,145,48),np.uint8)
            cv2.line(partial,(300,80),(300,355),(165,176,155),2)
            for image,kept in ((partial,True),(blank,False)):
                mapper.update(rgb,3,None)
                mapper.update(image,3.9,(0,0))
                self.assertEqual(mapper.outline is not None,kept)

    def test_local_box_without_global_map(self):
        from pitch_mapper import PenaltyOutline
        from player_tracker import PenaltyTracker
        t = PlayerTracker()
        t.teams = ("A","B")
        t.orientation.confirmed = True
        t.body = Mock(shift=(0,0),ids={},sizes={})
        t.body.pitch.view = None
        t.body.ball.point = (110,120)
        t.body.pitch.outline = PenaltyOutline(-1,np.float32([[300,60],[100,60],[100,310],[300,310]]),0)
        b = PenaltyTracker()
        for j,x in enumerate((314,293,285)):
            xy = (x,150)
            t.visible = [[],[xy]]
            t.body.ids = {xy:12}
            t.body.sizes = {xy:(14,30)}
            b.observe(t,Sample(j*.2,.2,seen=True),j*.2)
        r = b.stats(30,.4)
        self.assertEqual((r["di_kotak_b"],r["masuk_tanpa_bola_b"]),(1,1))
        self.assertEqual(r["di_kotak_a"],"")
        t.body.ball.measured = False
        b.observe(t,Sample(1.6,.2),1.6)
        self.assertEqual(b.marks[0][-1],"tidak_pasti")


class PenaltyTests(unittest.TestCase):
    def setUp(self):
        from player_tracker import PenaltyTracker
        self.boxes = PenaltyTracker()
        self.t = PlayerTracker()
        self.t.teams = ("Merah","Putih")
        self.t.orientation.confirmed = True
        self.t.body = Mock(shift=(0,0))
        self.t.body.pitch.view.ground.side_effect = lambda x,y:(x/5,y/5)
        self.t.body.pitch.view.column.side_effect = lambda u,y:u*5

    def frame(self,now,players,sample=None,paused=False):
        t = self.t
        t.visible = [[],[]]
        t.body.ids,t.body.sizes = {},{}
        for team,identity,u,v in players:
            key = (u*5,v*5-9.2)
            t.visible[team].append(key)
            t.body.sizes[key] = (10,20)
            t.body.ids[key] = identity
        self.boxes.observe(t,sample or Sample(now,.2),now,paused)
        return self.boxes.stats(30,now)

    def test_both_ends_and_roles(self):
        self.frame(0,[(0,1,87,31),(0,2,87,35),(1,3,18,34)])
        players = [(0,1,89,31),(0,2,89,35),(1,3,16,34),(1,4,91,37)]
        s = Sample(.2,.2,True,True,0,identity=1)
        self.frame(.2,players,s)
        r = self.frame(.4,players,s)
        self.assertEqual((r["pemain_masuk_a"],r["pemain_masuk_b"]),(2,1))
        self.assertEqual((r["masuk_pembawa_a"],r["masuk_tanpa_bola_a"]),(1,1))
        self.assertEqual((r["bek_lawan_a"],r["masuk_bersamaan_a"]),(1,1))

    def test_unknown_control_and_side_boundary(self):
        self.frame(0,[(1,3,10,12)])
        r = self.frame(.2,[(1,3,10,15)])
        self.assertEqual((r["masuk_tidak_pasti_b"],r["masuk_tanpa_bola_b"]),(1,0))
        self.assertEqual(self.boxes.stats(30,31)["pemain_masuk_b"],"")
        self.assertEqual(self.boxes.stats(60,31)["pemain_masuk_b"],1)

    def test_cut_first_sighting_and_direction_swap(self):
        self.frame(0,[(0,1,87,30)])
        self.frame(.2,[],paused=True)
        r = self.frame(.4,[(0,1,90,30)])
        self.assertEqual((r["di_kotak_a"],r["pemain_masuk_a"]),(1,0))
        self.t.direction = -1
        self.frame(.6,[(0,1,18,30)])
        r = self.frame(.8,[(0,1,16,30)])
        self.assertEqual(r["pemain_masuk_a"],1)
        self.t.orientation.conflict = True
        self.assertEqual(self.frame(1,[(0,1,16,30)])["di_kotak_a"],"")

    def test_missing_id_with_camera_pan(self):
        self.frame(0,[(0,None,87,34)])
        self.t.body.shift = (3,0)
        r = self.frame(.2,[(0,1,89,34)])
        self.assertEqual(r["pemain_masuk_a"],1)
        self.frame(.4,[(0,1,87,34),(0,2,87,34.2)])
        self.assertEqual(self.frame(.6,[(0,None,89,34)])["pemain_masuk_a"],1)

    def test_jitter_and_real_reentry(self):
        for i,x in enumerate((87,89,88.4,89,87,89)):
            r = self.frame(i/5,[(0,1,x,34)])
        self.assertEqual(r["pemain_masuk_a"],2)
        self.assertEqual(r["masuk_bersamaan_a"],0)


class OpennessTests(unittest.TestCase):
    def test_saba_needs_threats_at_both_ends(self):
        p = self.sample(lambda t:int(t//5)%2)
        p.last = 60
        original = p.openness()
        self.assertEqual(original["keterbukaan"],"Terbuka")
        p.form.saba_active = True
        self.assertEqual(p.openness()["keyakinan_keterbukaan"],"Rendah")
        self.assertLess(p.openness()["skor_keterbukaan"],65)
        p.shots.done = [(23,"a",10),(55,"a",15)]
        self.assertLess(p.openness(60,60)["skor_keterbukaan"],65)
        p.shots.done.append((56,"b",11))
        result = p.openness(60,60)
        self.assertEqual(result["keterbukaan"],"Terbuka")
        self.assertEqual(result["arah_gerak"],"Dua arah")
        from exchange import saba_text
        self.assertIn("NOR 1",saba_text(p,result,{"Putih":"NOR"}))
        p.form.saba_active = False
        self.assertFalse(saba_text(p,result,{}))
        self.assertEqual(p.openness(),original)

    def test_saba_window_and_direction(self):
        p = self.sample(lambda t:0,30)
        p.form.saba_active = True
        p.shots.done = [(0,"a",15),(50,"b",12),(60.1,"a",14)]
        self.assertLess(p.openness(60,60)["skor_keterbukaan"],65)
        self.assertEqual(p.openness(60,45)["skor_keterbukaan"],"")
        p.tracker.orientation.manual = False
        p.tracker.orientation.conflict = True
        self.assertEqual(p.openness(60,60)["skor_keterbukaan"],"")

    def test_saba_threats_count_when_the_running_was_missed(self):
        """In the logs of 30 December to 2 January 43 of 307 unread minutes had a threat at both ends."""
        from exchange import saba_text
        p = self.sample(lambda t:0)
        for i in range(200):
            p.samples[i] = (*p.samples[i][:2],None)
        p.last = 60
        p.shots.done = [(23,"a",10)]
        self.assertEqual((p.openness(60,60)["keterbukaan"],p.openness(60,60)["dasar_keterbukaan"]),("Data kurang",""))
        p.form.saba_active = True
        one = p.openness(60,60)
        self.assertEqual((one["keterbukaan"],one["skor_keterbukaan"]),("Data kurang",""))
        self.assertIn("Baru NOR yang terlihat mengancam",saba_text(p,one,{p.tracker.teams[0]:"NOR"}))
        p.shots.done.append((50,"b",11))
        both = p.openness(60,60)
        self.assertEqual((both["keterbukaan"],both["skor_keterbukaan"],both["keyakinan_keterbukaan"]),("Terbuka","","Rendah"))
        self.assertIn("terbuka",openness_text(both).lower())
        self.assertIn("belum yakin",openness_text(both))
        self.assertIn("Ancaman di kedua kotak",saba_text(p,both,{}))
        p.tracker.orientation.manual = False
        p.tracker.orientation.conflict = True
        self.assertEqual(p.openness(60,60)["keterbukaan"],"Data kurang")
        p.tracker.orientation.manual,p.tracker.orientation.conflict = True,False
        p.quality.append((60,False,False,False,"Replay"))
        self.assertEqual(p.openness(60,60)["keterbukaan"],"Jeda")

    def test_saba_runners_alone_do_not_prove_open_play(self):
        from exchange import saba_seen
        self.assertEqual(saba_seen((4,3),(0,1),(0,0)),"")
        self.assertEqual(saba_seen(("",None),(1,0),(0,2)),"ab")
        self.assertEqual(saba_seen((1,2),(0,0),(0,0)),"b")
        self.assertEqual(saba_seen(("",""),(0,0),(0,0)),"")

    def test_saba_archive_cases(self):
        from exchange import saba_openness
        self.assertEqual(saba_openness(59,2,(3,1),(0,1),(0,1))[0],65)
        self.assertEqual(saba_openness(72,3,(5,0),(1,0),(1,0))[0],64)
        self.assertLess(saba_openness(80,1,(3,3),(0,0),(0,0))[0],65)
        self.assertLess(saba_openness(80,3,(1,1),(0,0),(0,0))[0],65)

    def sample(self,side,tempo=80,seconds=60):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        for i in range(seconds*5+1):
            t = i/5
            team = side(t)
            runs = (4,0) if team==0 else (0,4) if team==1 else (0,0)
            p.samples.append((t,.2,Movement((6,6),runs,runs[::-1],(0,0),30,10,True)))
            p.tempo.append((t,tempo))
        return p

    def test_two_way_without_possession(self):
        p = self.sample(lambda t:int(t//5)%2)
        r = p.openness()
        self.assertEqual((r["keterbukaan"],r["dasar_keterbukaan"]),("Terbuka","Gerak pemain"))
        self.assertEqual(r["keyakinan_keterbukaan"],"Sedang")
        self.assertEqual(p.openness(120)["keterbukaan"],"Mengisi")

    def test_only_attacking_entries_raise_openness(self):
        p = self.sample(lambda t:int(t//5)%2,50)
        base = p.openness()["skor_keterbukaan"]
        p.entries.events = [(40.,"a"),(50.,"b")]
        for owners,gain in (((1,0),0),((0,1),2)):
            p.entries.origins = {t:[((t-2,i),(t-1,i)),i] for (t,_),i in zip(p.entries.events,owners)}
            self.assertEqual(p.openness()["skor_keterbukaan"],base+gain)
        self.assertLess(base,98)

    def test_one_way_and_closed(self):
        r = self.sample(lambda t:0,100).openness()
        self.assertEqual((r["keterbukaan"],r["arah_gerak"]),("Sedang","Satu arah · Merah"))
        self.assertEqual(self.sample(lambda t:None,20).openness()["keterbukaan"],"Tertutup")

    def test_insufficient_and_pause(self):
        p = self.sample(lambda t:0)
        for i in range(200):
            t,dt,_ = p.samples[i]
            p.samples[i] = (t,dt,None)
        self.assertEqual(p.openness()["keterbukaan"],"Data kurang")
        p.quality.append((60,False,False,False,"Replay"))
        self.assertEqual(p.openness()["keterbukaan"],"Jeda")

    def replay(self,p,start,end):
        """Turn part of the sampled minute into a replay."""
        for i,(t,dt,_) in enumerate(p.samples):
            hidden = start<=t<=end
            if hidden:
                p.samples[i] = (t,0.,None)
            p.quality.append((t,not hidden,not hidden,False,"Dugaan replay" if hidden else ""))
        return p

    def test_a_replay_does_not_erase_the_minute(self):
        side = lambda t:int(t//5)%2
        whole = self.replay(self.sample(side),-2,-1).openness()
        self.assertEqual(whole["detik_dinilai"],60)
        for start,end in ((0,25),(20,45),(35,60)):          # also when it is still going on
            r = self.replay(self.sample(side),start,end).openness()
            self.assertEqual(r["keterbukaan"],whole["keterbukaan"])
            self.assertAlmostEqual(r["skor_keterbukaan"],whole["skor_keterbukaan"],delta=8)
            self.assertAlmostEqual(r["detik_dinilai"],35,delta=1)
            self.assertEqual(r["keyakinan_keterbukaan"],"Rendah")
            self.assertIn("dari 35 detik permainan",openness_text(r))
        self.assertNotIn("detik permainan",openness_text(whole))
        self.assertEqual(self.replay(self.sample(side),20,60).openness()["keterbukaan"],"Jeda")
        self.assertEqual(self.replay(self.sample(side),10,50).openness()["keterbukaan"],"Data kurang")

    def test_a_replay_does_not_fill_the_first_minute(self):
        side = lambda t:int(t//5)%2
        for seconds,start in ((33,31),(45,32)):
            r = self.replay(self.sample(side,seconds=seconds),start,seconds).openness()
            self.assertEqual((r["keterbukaan"],r["skor_keterbukaan"]),("Mengisi",""))
        self.assertEqual(self.replay(self.sample(side,seconds=80),75,80).openness(120)["keterbukaan"],"Mengisi")

    def test_the_ball_counts_in_part_of_a_minute_too(self):
        p = self.replay(self.sample(lambda t:int(t//5)%2),35,60)
        self.assertEqual(p.openness()["dasar_keterbukaan"],"Gerak pemain")
        p.possession.history.extend(NS(time=i/5,dt=.2,owner=0,confirmed_at=None,formation=None,entry=False,absolute=None,
                                       lateral=None,seen=False,mapped=False,reason="Dekat",passed=False)
                                    for i in range(1,176))
        p._live.clear()
        p.possession.metrics = lambda *_:{}
        self.assertEqual(p.openness()["dasar_keterbukaan"],"Gerak + bola")

    def test_no_trend_from_part_of_a_minute(self):
        side = lambda t:None if t<60 else int(t//5)%2
        self.assertEqual(self.replay(self.sample(side,seconds=120),-2,-1).openness()["tren_keterbukaan"],"Naik")
        r = self.replay(self.sample(side,seconds=120),70,95).openness()
        self.assertNotEqual(r["skor_keterbukaan"],"")
        self.assertEqual(r["tren_keterbukaan"],"")

    def test_trend_and_csv(self):
        p = self.sample(lambda t:None if t<60 else int(t//5)%2,seconds=120)
        self.assertEqual(p.openness()["tren_keterbukaan"],"Naik")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"open.csv"
            with AnalysisLogger(path) as logger:
                ReportClock(p,TempoTracker(),logger,0).tick(120)
            for suffix,key in [("_60s","keterbukaan"),("_15s","keterbukaan_60s")]:
                with path.with_stem("open"+suffix).open(encoding="utf8") as f:
                    report = list(csv.DictReader(f))[-1]
                    self.assertEqual(report[key],"Terbuka")
                    self.assertIn("masuk_tanpa_bola_b"+("_60s" if suffix=="_15s" else ""),report)


class ReportTests(unittest.TestCase):
    def test_minute_separates_runs_from_attacks_and_excludes_pause(self):
        self.fill(lambda t: 0 if t%5<3 else None)
        self.add_control(lambda t: 0)
        clock = ReportClock(self.p,self.tempo,Mock(),0)
        clock.tick(60)
        rows = list(reversed(clock.history))
        self.assertIn("lebih sering menyerang",clock.minute)
        self.assertEqual(minute_summary(rows)["tempo_rata"],50)
        for r in rows[:2]:
            r["pola"] = "BUILD UP"
        rows[2].update(pola="JEDA",indeks_tempo="",jenis_tempo="-")
        summary = minute_summary(rows)
        self.assertEqual(summary["jeda"],1)
        self.assertEqual(summary["porsi_maju_a"],100)
        self.assertEqual(summary["kesimpulan"],"Belum ada pola berkelanjutan")
        rows[1]["warna_a"] = "Biru"
        self.assertEqual(minute_summary(rows)["maju_a"],"")

    def setUp(self):
        self.p = MatchPatterns()
        self.p.reset(("Merah","Putih"))
        self.tempo = TempoTracker(5)

    def fill(self,side,pause=False):
        for i in range(151):
            t = i/5
            a = side(t)
            runs = (3,0) if a==0 else (0,3) if a==1 else (0,0)
            m = Movement((6,6),runs,runs[::-1],(0,0),30,10,True)
            self.p.samples.append((t,.2,None if pause else m))
            self.p.quality.append((t,True,True,False,"Dugaan replay" if pause else ""))
            self.tempo.observe(0,pan_px=12 if t<=15 else 0,player_motion=8 if t<=15 else 0,now=t)

    def add_control(self,side):
        for i in range(151):
            self.p.possession.record(Sample(i/5,.2,True,True,side(i/5),x=80,zone=3))

    def test_partial_back_control_vetoes_forward_runs(self):
        self.fill(lambda t: 0)
        for i in range(11):
            self.p.possession.record(Sample(i/5,.2,True,True,0,x=15,zone=1))
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("INDIKASI POSSESSION",""))

    def test_resumed_live_does_not_use_previous_pause(self):
        self.p.paused = "Replay"
        self.assertEqual(self.p.live_phase(),"JEDA")
        self.p.paused = ""
        self.p.possession.record(Sample(1,.2,True,True,0,x=15,zone=1))
        self.assertEqual(self.p.live_phase(),"Merah · Possession belakang")

    def test_deadlines_and_separate_tempos(self):
        self.fill(lambda t: 0 if t<=15 else 1)
        self.add_control(lambda t: 0 if t<=15 else 1)
        with tempfile.TemporaryDirectory() as d:
            with AnalysisLogger(Path(d)/"match.csv") as logger:
                clock = ReportClock(self.p,self.tempo,logger,0)
                self.assertEqual(clock.tick(14.9),1)
                self.assertFalse(clock.history)
                clock.tick(30.3)
                clock.tick(30.4)
            with (Path(d)/"match_15s.csv").open(encoding="utf8") as f:
                first,second = list(csv.DictReader(f))
        self.assertEqual((first["detik"],second["detik"]),("15","30"))
        self.assertEqual((first["tempo"],second["tempo"]),("TINGGI","LAMBAT"))
        self.assertEqual((first["tren_tempo"],second["tren_tempo"]),("","Turun"))
        self.assertEqual((first["menyerang"],first["bertahan"]),("Merah","Putih"))
        self.assertEqual((second["menyerang"],second["bertahan"]),("Putih","Merah"))

    def test_alternating_runs_without_ball_are_estimates(self):
        self.fill(lambda t: 0 if t<7 else 1)
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("GERAK BERGANTIAN",""))
        self.assertIn("Estimasi",r["dasar"])
        r = self.p.report_15(30)
        self.assertEqual((r["gelombang_b"],r["menyerang"]),(0,""))

    def test_own_half_possession_overrides_runs(self):
        self.fill(lambda t: 0)
        for i in range(76):
            self.p.possession.record(Sample(i/5,.2,True,True,0,x=15,zone=1))
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("POSSESSION",""))

    def test_dominant_team_still_faces_a_reply(self):
        self.fill(lambda t: 1 if t<=1 else 0 if t%3<2 else None)
        self.add_control(lambda t: 1 if t<=2 else 0)
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("SERANGAN DOMINAN","Merah"))
        self.assertGreater(r["gelombang_b"],0)

    def test_pressing_requires_nearby_opponents_during_opposing_runs(self):
        self.fill(lambda t: 0)
        for i in range(76):
            self.p.possession.record(Sample(i/5,.2,True,True,1,x=48,zone=2,close_opponent=True))
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("INDIKASI PRESSING",""))
        self.assertIn("Merah menekan",r["kesimpulan"])
        for s in self.p.possession.history:
            s.close_opponent = False
        self.assertEqual(self.p.report_15(15)["pola"],"BUILD UP")

    def test_no_logging_still_reports_pauses_and_missing_video(self):
        self.fill(lambda t: None,True)
        clock = ReportClock(self.p,self.tempo,AnalysisLogger(None),0)
        clock.tick(45)
        self.assertEqual([r["pola"] for r in clock.history],
                         ["BELUM TERKONFIRMASI","JEDA","JEDA"])
        self.assertEqual(clock.history[0]["tempo"],"BELUM TERUKUR")

    def test_the_corner_rule_hears_that_the_clock_stands(self):
        rgb = np.full((360,640,3),(70,140,45),np.uint8)
        for readings,stands in ((("67:10","67:17","67:18"),True),(("67:10","67:24","67:38"),False)):
            p,board = MatchPatterns(),ScoreTracker()
            now = time.monotonic()
            for k,reading in enumerate(readings):
                board.observe_clock(reading,now-6+2.9*k)
            with patch.object(p.corners,"observe",return_value=None) as corners:
                update_analysis_labels(self.tempo,MatchAnalyzer(),*(Mock() for _ in range(3)),8.,0.,0.,1.,1.,
                                       score_tracker=board,players=(p,Mock()),rgb=rgb)
            self.assertEqual(corners.call_args.kwargs["dead"],stands)

    def test_the_corner_rule_hears_of_the_taker_beside_the_pitch(self):
        p = MatchPatterns()
        view = Mock(ground=lambda x,y:(x/10,y/10))
        p.tracker.body = NS(pitch=NS(view=view),ball=NS(point=None,measured=False),people=[(300.,200.,14.,30.,.7)],
                            low=[(148.,331.,17.,48.,.6)])
        p.possession.record(Sample(1.,.1,True,False,0))
        with patch.object(p.corners,"observe",return_value=None) as corners:
            p.follow_plates(np.full((360,640,3),(70,140,45),np.uint8),None,1.,False)
        self.assertEqual([round(x) for x,_,_ in corners.call_args.kwargs["feet"]],[300,148])
        self.assertEqual(len(corners.call_args.args[2]),1)          # but he is not one of those on the pitch

    def test_a_long_pause_is_told_once(self):
        """Seen live: the stream stopped, and the same line came every 15 seconds for minutes."""
        self.fill(lambda t: None,True)
        rows = []
        clock = ReportClock(self.p,self.tempo,NS(match_number=1,write_15=rows.append,write_60=rows.append,
                                                 write_summary=lambda:None),0)
        with patch("builtins.print") as told:
            report = self.p.report_15
            pause = dict(pola="JEDA",kesimpulan="Banyak jeda atau tayangan ulang (terbanyak: Gambar diam).",keyakinan="TINGGI")
            with patch.object(self.p,"report_15",side_effect=lambda end:{**report(end),**pause}):
                clock.tick(150)
            lines = [c.args[0] for c in told.call_args_list]
            self.assertEqual(sum("Gambar diam" in line for line in lines),2)
            self.assertEqual(sum("Masih jeda" in line for line in lines),1)
            self.assertEqual(len(lines),3)
            self.assertEqual(len(rows),10+2)            # the files keep every one
            told.reset_mock()
            clock.tick(165)                             # something else again
            self.assertEqual(len(told.call_args_list),1)
            self.assertNotIn("jeda",told.call_args_list[0].args[0].lower())

    def test_partial_movement_does_not_hide_loose_ball_location(self):
        for i in range(76):
            t = i/5
            self.p.samples.append((t,.2,None))
            self.p.possession.record(Sample(t,.2,True,True,absolute=93,lateral=30))
        r = self.p.report_15(15)
        self.assertEqual((r["pola"],r["menyerang"]),("WILAYAH BOLA",""))
        self.assertIn("kanan",r["kesimpulan"])
        self.assertEqual(r["keyakinan"],"RENDAH")

    def test_formation_fallback_and_cut(self):
        for cut in (False,True):
            self.p.reset(("A","B"))
            for i in range(76):
                t = i/5
                self.p.samples.append((t,.2,None))
                s = Sample(t,0 if cut and i==38 else .2)
                s.formation = (3,-2) if i<38 else (-2,3)
                self.p.possession.record(s)
            r = self.p.report_15(15)
            self.assertEqual(r["pola"]=="GERAK BERGANTIAN",not cut)
            self.assertEqual(r["keyakinan"],"RENDAH")

    def test_pan_does_not_move_formation_or_make_tempo_high(self):
        tracker = PlayerTracker()
        tracker.body = Mock(shift=(35,0))
        tracker.body.pitch.view.ground.side_effect = lambda x,y: (x/10,y/10)
        for pan in (0,35):
            players = [(i%2,100+pan+i*20,100,((100+pan+i*20)/10,10)) for i in range(6)]
            identities = {(r[1],r[2]):i for i,r in enumerate(players)}
            shift = tracker.formation(players,identities,.2)
        self.assertEqual(shift,(0.,0.))
        for i in range(76):
            self.tempo.observe(0,pan_px=45,player_motion=0,now=i/5)
        self.assertEqual(self.tempo.interval(15)[0],"LAMBAT")

    def test_tempo_ignores_missing_sources_but_keeps_observed_zeroes(self):
        evidence = dict(laju_pemain=80,progres_bola="",pergantian="",gerak_formasi="")
        self.assertEqual(self.tempo.interval(15,evidence),("TINGGI",80))
        evidence.update(progres_bola=0,pergantian=0,gerak_formasi=0)
        self.assertEqual(self.tempo.interval(15,evidence),("LAMBAT",26.7))
        for i in range(76):
            self.tempo.observe(0,pan_px=40,player_motion=10,now=i/5)
        self.assertEqual(self.tempo.interval(15,evidence),("SEDANG",34))

    def test_control_can_explain_play_without_valid_runs(self):
        for i in range(76):
            t = i/5
            self.p.samples.append((t,.2,None))
            self.p.possession.record(Sample(t,.2,True,True,1,x=20,zone=1))
        report = self.p.report_15(15)
        self.assertEqual((report["pola"],report["dasar"]),("POSSESSION","Kontrol bola"))
        self.assertEqual(report["menyerang"],"")

    def test_reset_stats_keeps_auto_teams_without_forcing_manual_direction(self):
        self.p.reset()
        self.p.tracker.teams = ("Biru","Putih")
        self.p.tracker.direction = -1
        self.p.reset_stats()
        self.assertEqual(self.p.tracker.teams,("Biru","Putih"))
        self.assertFalse(self.p.tracker.orientation.manual)
        self.assertEqual(self.p.tracker.direction,-1)


class SceneTests(unittest.TestCase):
    def test_cut_cluster_freeze_and_recovery(self):
        gate = SceneFilter()
        field = np.full((360,640,3),(50,150,55),np.uint8)
        self.assertFalse(gate.observe(field,0,22,.6))
        self.assertEqual(gate.observe(field,.2,86,.3),"Transisi kamera")
        self.assertFalse(gate.observe(field,.6,2,.8))
        self.assertEqual(gate.observe(field,.8,87,.2),"Dugaan replay")
        self.assertEqual(gate.observe(field,2,0,1),"Gambar diam")
        self.assertFalse(gate.observe(field+8,2.2,1,.9))
        self.assertEqual(gate.observe(np.zeros_like(field),8,1,.9),"Di luar lapangan")

    def test_pause_skips_detector_and_breaks_sequence(self):
        p = MatchPatterns()
        p.configure_sides("A","B","Kiri")
        p.tracker.observe = Mock(return_value=Movement((5,5),(3,0),(0,2),(0,1),40,7,True))
        p.observe(None,0,60)
        p.observe(None,.2,80,"Dugaan replay")
        p.observe(None,.4,90,"Dugaan replay")
        self.assertEqual(p.tracker.observe.call_count,1)
        self.assertEqual(p.metrics(30)["level_analisis"],0)
        self.assertEqual(p.metrics(30)["tempo_rata"],60)
        self.assertIsNone(p.current)
        p.observe(None,.6,40)
        self.assertEqual(p.samples[-1][1],0)
        self.assertEqual(p.possession.our_direction,1)
        self.assertEqual(p.metrics(30)["status_tayangan"],"Aktif")

    def test_pause_does_not_inflate_tempo_or_camera_activity(self):
        tempo,analyzer = TempoTracker(),MatchAnalyzer()
        for i in range(40):
            pause = "Dugaan replay" if 10<i<30 else ""
            speed = 70 if pause else 0
            level = tempo.observe(0,speed,speed,now=i*.2,pause=pause)
            analyzer.observe(0,speed,speed,now=i*.2,pause=pause)
        self.assertEqual(level[3],0)
        self.assertFalse(analyzer._attacks)
        self.assertEqual(len(analyzer._replays),1)

    def test_partial_levels_do_not_promote_tactical_status(self):
        p = MatchPatterns()
        p.configure_sides("A","B","Kiri")
        for i in range(1,6):
            t = i*.2
            p.samples.append((t,.2,None))
            p.quality.append((t,True,i>=2,False,""))
            p.possession.record(Sample(t,.2,i>=3,i>=3,0 if i>=4 else -1,
                                       absolute=80 if i>=3 else None,lateral=34,x=80,zone=3))
            data = p.metrics(30)
            self.assertEqual(data["level_analisis"],min(i,4))
            self.assertEqual(data["status_bola"],"Data kurang")
        self.assertEqual(data["area_kita"],6)
        data.update(valid_persen=85,penguasaan_valid_pct=75,status_bola="Sedang")
        self.assertEqual(p.analysis_level(data,True,"")[0],5)


class MotionTests(unittest.TestCase):
    def test_pan_does_not_count_as_player_motion(self):
        a = np.random.default_rng(4).uniform(0, 255, (90,160)).astype("f")
        for dx,dy in [(4,0),(-7,3),(2,-4)]:
            b = np.roll(a,(dy,dx),(0,1))
            _,_,motion,_ = estimate_camera_and_player_motion(a,b,1,1)
            self.assertEqual(motion,0)

    def test_unique_tracks(self):
        tracks = pair_tracks([(10,20),(11,20),(100,70)],[(15,20),(115,70)],(5,0),.2)
        self.assertEqual([t[2] for t in tracks],[0,50])

    def test_windows(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        for i in range(901):
            a = (3,0) if i%50<25 else (0,3)
            p.samples.append((i/5,.2,Movement((6,6),a,a[::-1],(0,0),30,10,True)))
        for w in p.windows:
            self.assertEqual(p.summary(w)[0],"Data kurang")
            self.assertGreater(p.metrics(w)["pergantian"],0)
        p.swap()
        self.assertEqual(len(p.samples),901)
        self.assertEqual(p.tracker.direction,-1)
        p.reset()
        for i in range(151):
            p.samples.append((i/5,.2,None))
        self.assertEqual(p.summary(30)[0],"Data kurang")

    def test_intervals(self):
        p = MatchPatterns()
        p.reset(("A","B"))
        with tempfile.TemporaryDirectory() as d:
            with AnalysisLogger(Path(d)/"match.csv") as log:
                for i in range(301):
                    f = (3,1) if i < 225 else (0,4)
                    m = Movement((6,6),f,(1,1),(0,0),30,10,True)
                    p.samples.append((i/5,.2,m))
                    p.tempo.append((i/5,20 if i<=150 else 80))
                    log.record_interval(p,i/5,None)
                log.record_interval(p,60,None)
            with (Path(d)/"match_30s.csv").open() as stream:
                first,second = list(csv.DictReader(stream))
            self.assertEqual(first["gelombang_a"],"1")
            self.assertEqual(first["estimasi_telat_b"],"1")
            self.assertEqual(second["pergantian_per_menit"],"2.0")
            self.assertEqual(second["tren"],"Meningkat")
            self.assertEqual(second["rata_maju_b"],"4.0")
            self.assertEqual(second["status_bola"],"Data kurang")
            self.assertEqual(second["tekanan_d_b"],"")

    def test_csv(self):
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"sample.csv"
            with AnalysisLogger(path) as log:
                log._last_write = -100
                log.maybe_write((None,"","",0,0,0,0),(None,"","",0,0,0,0),player_values=p.report()[1])
            with path.open(encoding="utf-8") as stream:
                header,row = list(csv.reader(stream))
            self.assertEqual(len(header),len(row))
            self.assertIn("Merah",row[header.index("tim_a")])

class MarkerTests(unittest.TestCase):
    def setUp(self):
        from player_tracker import PlayerTracker
        self.p = PlayerTracker()
        self.p.visible = [[(100,120)],[(200,120)]]
        self.frame = np.full((360,640,3),(60,135,32),dtype=np.uint8)
        self.frame[112:128,95:105]=(245,245,245)
        self.frame[112:128,195:205]=(175,15,15)
        self.p.markers.update(self.frame,0,self.p,0)

    def test_pan_and_expiry(self):
        self.p.visible = [[],[(206,120)]]
        moved = np.roll(self.frame,6,axis=1)
        teams = self.p.markers.update(moved,.2,self.p,.2)
        self.assertAlmostEqual(teams[0][0].x,106,delta=1)
        self.assertEqual(len(teams[1]),1)
        teams = self.p.markers.update(moved,.51,self.p,.51)
        self.assertFalse(teams[0])
        self.assertEqual(len(teams[1]),1)

    def test_cut_and_swap(self):
        teams = self.p.markers.update(np.zeros_like(self.frame),.1,self.p,0)
        self.assertFalse(any(teams))
        p = MatchPatterns()
        p.tracker = self.p
        p.swap()
        self.assertFalse(any(p.tracker.markers.boxes))
        self.assertFalse(p.tracker.visible)

class OfficialTests(unittest.TestCase):
    def setUp(self):
        self.filter = OfficialFilter()
        self.frame = np.full((360,640,3),(60,135,32),np.uint8)
        self.rows = [(x,150,16,32,.9) for x in (100,160,220,280)]
        for x,y,*_ in self.rows:
            self.frame[140:151,x-5:x+5] = (205,24,24)
            self.frame[151:159,x-5:x+5] = 225
        self.frame[151:159,275:285] = 30

    def detect(self,t,ref="Otomatis",assistants=True,view=None):
        return self.filter.observe(self.frame,self.rows,dict(enumerate(range(10,14))),
                                   shirt_masks(self.frame),("Merah","Putih"),t,ref,assistants,view)

    def test_same_shirt_needs_persistent_distinct_shorts(self):
        self.assertFalse(self.detect(0))
        self.assertFalse(self.detect(.2))
        self.assertEqual(self.detect(.4),{3})
        self.assertEqual(self.filter.excluded,{13})
        self.frame[151:159,275:285] = 225
        self.assertFalse(self.detect(.6,"Merah"))
        self.assertFalse(self.filter.excluded)

    def test_third_kit_and_manual_color(self):
        self.frame[140:151,275:285] = (235,205,24)
        self.assertEqual(self.detect(0),{3})
        self.frame[151:159,275:285] = 225
        self.assertEqual(self.detect(.2,"Kuning"),{3})
        self.assertFalse(self.detect(.4,None,False))

    def test_assistant_filter_is_independent(self):
        view = Projection(320,165,0,15,52.5,0)
        self.assertFalse(self.detect(0,None,True,view))
        self.assertEqual(self.detect(.2,None,True,view),{3})
        self.assertFalse(self.detect(.4,"Otomatis",False,view))

    def test_settings_survive_swap_and_stats_reset(self):
        p = MatchPatterns()
        p.configure_sides("Biru","Putih","Kiri","Gelap",False)
        p.swap()
        p.reset_stats()
        self.assertEqual((p.tracker.referee,p.tracker.assistants),("Gelap",False))

    def test_excluded_id_does_not_leave_an_optical_flow_box(self):
        p = PlayerTracker()
        p.body = Mock(ids={},sizes={},officials=Mock(excluded={13}))
        p.visible = [[],[]]
        p.markers.update(self.frame,0,p,0)
        p.markers.boxes[0] = [Marker(280,150,0,identity=13)]
        self.assertFalse(any(p.markers.update(self.frame,.2,p,.2)))


class BodyTrackingTests(unittest.TestCase):
    def test_preview_keeps_tracked_box_through_one_miss_without_new_measurement(self):
        markers = PlayerTracker().markers
        body = Mock(ids={(101,120):9},sizes={(101,120):(20,32)})
        markers.boxes[0] = [Marker(100,120,0,size=(14,24),identity=9)]
        markers._correct(0,[(101,120)],{},.2,body)
        markers._correct(0,[],{},.58,body)
        box = markers.boxes[0][0]
        self.assertTrue(14<box.size[0]<20)
        self.assertEqual(box.seen,.2)
        markers._correct(0,[],{},.7,body)
        self.assertFalse(markers.boxes[0])

    def test_grass_does_not_keep_stale_marker(self):
        from player_tracker import MarkerTracker, Marker
        pitch = np.full((360,640),255,np.uint8)
        marker = Marker(100,120,0)
        self.assertFalse(MarkerTracker._has_foreground(pitch,marker))
        pitch[116:123,98:104] = 0
        self.assertTrue(MarkerTracker._has_foreground(pitch,marker))

    def test_model_and_reset(self):
        from vision_yolo import BodyTracker
        body = BodyTracker()
        pitch = np.full((360,640,3),(60,135,32),np.uint8)
        self.assertEqual(body.detect(pitch,0,(),{}),[])
        body.reset()
        self.assertFalse(body.ids)
        self.assertFalse(body.colors)

class TrackingRegressionTests(unittest.TestCase):
    def test_crossing_prefers_identity(self):
        from types import SimpleNamespace
        from player_tracker import Marker, MarkerTracker
        t = MarkerTracker()
        t.boxes[0] = [Marker(100,120,0,identity=1),Marker(110,120,0,identity=2)]
        body = SimpleNamespace(ids={(109,120):1,(101,120):2},sizes={})
        t._correct(0,[(109,120),(101,120)],{},.2,body)
        self.assertEqual([b.identity for b in t.boxes[0]],[1,2])
        self.assertAlmostEqual(t.boxes[0][0].x,105.4)

    def test_pitch_shift_and_blank(self):
        from vision_yolo import camera_shift
        a = np.zeros((246,600),np.float32)
        self.assertIsNone(camera_shift(a,a,a,a))
        a[70:160,70:74] = 150
        a[120:125,70:215] = 160
        b = np.roll(a,(3,23),axis=(0,1))
        np.testing.assert_allclose(camera_shift(a,b,a,b),(23,3),atol=.8)

    def test_pan_does_not_invent_runs(self):
        from player_tracker import pair_tracks
        tracks=pair_tracks([(100,90),(170,90)],[(115,86),(185,86)],(15,-4),.2)
        self.assertEqual([t[2] for t in tracks],[0,0])

    def test_invalid_sample_is_not_repeated(self):
        from unittest.mock import Mock
        p=MatchPatterns()
        valid=Movement((4,4),(2,0),(0,2),(0,1),40,8,True)
        p.tracker.observe=Mock(side_effect=[valid,None,valid])
        for t in (0,.2,.4):
            p.observe(None,t)
        self.assertIsNone(p.samples[1][2])
        self.assertEqual(p.samples[2][1],0.)

    def test_chase_requires_same_lane_and_runner_ahead(self):
        from player_tracker import PlayerTracker
        from unittest.mock import patch
        p = PlayerTracker()
        p.teams = ("Biru","Putih")
        pic = np.zeros((360,640,3),np.uint8)
        for lane, expected in [(125,1),(231,0)]:
            p.previous = None
            points = [("Biru",100,120),("Biru",180,195),
                      ("Putih",75,lane),("Putih",230,210)]
            moved = [(c,x+(6 if i in (0,2) else 0),y) for i,(c,x,y) in enumerate(points)]
            with patch("player_tracker.shirts",side_effect=[points,moved]), patch(
                    "player_tracker.cv2.phaseCorrelate",return_value=((0.,0.),1.)):
                p.observe(pic,0)
                result=p.observe(pic,.2)
            self.assertEqual(result.chase,(0,expected))

class DisplaySyncTests(unittest.TestCase):
    def test_stationary_and_missing_are_distinct(self):
        from player_tracker import Marker, visible_motion
        p = MatchPatterns()
        p.current = Movement((2,2),(1,1),(0,0),(0,0),40,4,True)
        p.last = 1.
        still = Marker(100,120,1.,0.)
        held = Marker(90,110,.9,65.)
        unknown = Marker(145,140,1.)
        teams = [[still,held,unknown,Marker(120,115,1.,30.)],
                 [Marker(160,140,1.,-28.),Marker(190,120,1.,24.)]]
        m, arrows = visible_motion(teams,p,1.1)
        self.assertEqual(m.forward,(1,1))
        self.assertEqual(m.back,(0,1))
        self.assertEqual(arrows[id(still)],0)
        self.assertNotIn(id(held),arrows)
        self.assertNotIn(id(unknown),arrows)
        self.assertEqual(visible_motion(teams,p,1.3),(None,{}))

    def test_reverse_team_direction(self):
        from player_tracker import Marker, visible_motion
        p = MatchPatterns()
        p.tracker.direction = -1
        p.last = 1.
        p.current = Movement((2,2),(1,1),(0,0),(0,0),40,4,True)
        teams = [[Marker(50,100,1.,-3.),Marker(70,100,1.,-2.)],
                 [Marker(120,130,1.,3.5),Marker(150,130,1.,2.)]]
        m, arrows = visible_motion(teams,p,1.)
        self.assertEqual(m.forward,(1,1))
        self.assertEqual(m.back,(0,0))
        self.assertEqual(sorted(arrows.values()),[-1,0,0,1])

    def test_delayed_preview_uses_sample_time_and_expires(self):
        from player_tracker import visible_motion
        p = MatchPatterns()
        p.current = Movement((2,2),(1,1),(0,0),(0,0),40,4,True)
        p.last = 10.013
        tr = p.tracker
        tr.visible = [[(90,100),(120,100)],[(200,120),(250,120)]]
        tr.tracks = [[(90,100,34),(120,100,0)],[(200,120,-31),(250,120,0)]]
        frame = np.full((360,640,3),(60,135,32),np.uint8)
        for team in tr.visible:
            for x,y in team:
                frame[y-5:y+5,x-4:x+4] = 240
        for now in (10.052,10.11):
            boxes = tr.markers.update(frame,now,tr,p.last)
            m, arrows = visible_motion(boxes,p,now)
            self.assertEqual(m.forward,(1,1))
            self.assertEqual(sum(bool(v) for v in arrows.values()),2)
        self.assertEqual(visible_motion(boxes,p,10.30),(None,{}))
        p.last = 10.31
        self.assertEqual(visible_motion(boxes,p,10.32),(None,{}))

class GoalDirectionTests(unittest.TestCase):
    def setUp(self):
        self.teams = ("Merah","Putih")
        self.red_left = [(c,x,150) for c,x in (("Merah",190),("Merah",230),
                                              ("Putih",360),("Putih",400))]
        self.red_right = [(c,640-x,y) for c,x,y in self.red_left]

    def test_cropped_goal_both_sides_and_pitch_position(self):
        import cv2
        from vision_yolo import goal_keeper
        from pitch_mapper import PitchMapper
        rgb = np.full((360,640,3),(75,140,55),np.uint8)
        cv2.line(rgb,(140,90),(69,189),(245,245,245),2)
        self.assertIsNone(goal_keeper(rgb,[(68,134,12,29,.8)]))
        cv2.line(rgb,(287,86),(239,295),(245,245,245),2)
        for side,img,x in [(-1,rgb,68),(1,cv2.flip(rgb,1),571)]:
            pitch = PitchMapper()
            self.assertEqual(goal_keeper(img,[(x,134,12,29,.8)],pitch,1),(side,x,134))
            self.assertEqual(pitch.view.field_x,52.5+36*side)

    def test_goal_requires_person_and_area(self):
        import cv2
        from vision_yolo import goal_keeper
        rgb = np.full((360,640,3),(75,140,55),np.uint8)
        keeper = [(80,180,15,30,.9)]
        self.assertIsNone(goal_keeper(rgb,keeper))
        cv2.line(rgb,(82,124),(217,124),(250,250,250),2)
        cv2.line(rgb,(217,124),(146,265),(250,250,250),2)
        self.assertIsNone(goal_keeper(rgb,[]))
        self.assertEqual(goal_keeper(rgb,keeper),(-1,80,180))

    def test_requires_repeat_and_stronger_evidence_to_flip(self):
        from player_tracker import AttackDirection
        d = AttackDirection()
        def vote(t,side,points,current):
            return d.observe(t,(side,320+side*240,150),points,self.teams,current)
        self.assertEqual(vote(0,1,self.red_right,1),1)
        self.assertEqual(vote(.2,1,self.red_right,1),-1)
        self.assertTrue(d.confirmed)
        for i in range(4):
            self.assertEqual(vote(10+i*.2,-1,self.red_left,-1),-1)
        self.assertEqual(vote(11,-1,self.red_left,-1),1)

    def test_fresh_goal_evidence_overrides_old_votes(self):
        from player_tracker import AttackDirection
        d = AttackDirection()
        for i in range(16):
            d.observe(i/10,(1,560,150),self.red_right,self.teams,-1)
        direction = -1
        for i in range(9):
            direction = d.observe(1.6+i*.2,(-1,80,150),self.red_left,self.teams,direction)
        # One contrary scene only raises a doubt, however long it lasts.
        self.assertEqual(direction,-1)
        self.assertTrue(d.conflict)
        for i in range(9):
            direction = d.observe(10+i*.2,(-1,80,150),self.red_left,self.teams,direction)
        self.assertEqual(direction,1)
        self.assertFalse(d.conflict)

    def scenes(self,d,plan,direction,start=0):
        """Scenes ten seconds apart; True supports direction -1, False opposes it."""
        for n,support in enumerate(plan):
            for i in range(8):
                direction = d.observe(start+n*10+i*.2,(1,560,150) if support else (-1,80,150),
                                      self.red_right if support else self.red_left,self.teams,direction)
        return direction

    def test_established_direction_survives_two_wrong_scenes(self):
        from player_tracker import AttackDirection
        d = AttackDirection()
        self.assertEqual(self.scenes(d,(True,True,True),-1),-1)
        self.assertEqual(self.scenes(d,(False,True,False),-1,30),-1)
        self.assertEqual(self.scenes(d,(False,False),-1,60),1)

    def test_new_half_needs_one_clear_scene(self):
        from player_tracker import AttackDirection
        d = AttackDirection()
        self.scenes(d,(True,True,True),-1)
        d.new_half()
        self.assertEqual(self.scenes(d,(False,),-1,30),1)

    def test_manual_lock_until_relearn(self):
        p=MatchPatterns()
        p.reset(self.teams)
        for i in range(7):
            self.assertEqual(p.tracker.orientation.observe(
                i*.2,(1,560,150),self.red_right,self.teams,1),1)
        p.reset()
        self.assertFalse(p.tracker.orientation.manual)
        p.swap()
        self.assertTrue(p.tracker.orientation.manual)

    def test_direction_correction_breaks_run_without_erasing_history(self):
        from unittest.mock import Mock
        p=MatchPatterns()
        p.samples.append((1,.2,None))
        p.tempo.append((1,50))
        p.tracker.observe=Mock(side_effect=lambda rgb,t:setattr(p.tracker,"direction",-1))
        p.observe(None,2)
        self.assertEqual(list(p.samples),[(1,.2,None),(2,0,None)])
        self.assertEqual(p.metrics(1.5)["tempo_rata"],50)
        self.assertEqual(p.metrics(1.5)["perubahan_arah"],1)

    def test_missing_interval_keeps_tempo_and_recovers_trend(self):
        from unittest.mock import Mock
        p = MatchPatterns()
        p.reset(self.teams)
        run = Movement((4,4),(3,0),(0,2),(0,1),40,8,True)
        p.tracker.observe = Mock(return_value=run)
        for i in range(451):
            missing = 150 < i <= 300
            p.tracker.detected = 0 if missing else 8
            p.tracker.visible = () if missing else ([(1,2)],[(3,4)])
            p.tracker.observe.return_value = None if missing else run
            p.observe(None,i/5,20 if i <= 150 else 80)
        gap = p.metrics(30,60)
        self.assertEqual(gap["tempo_rata"],80)
        self.assertEqual(gap["valid_persen"],0)
        self.assertEqual(gap["status_data"],"Pemain kurang")
        self.assertNotIn("intensitas",gap)
        recovered = p.metrics(30,90)
        self.assertEqual(recovered["tren"],"Meningkat")
        self.assertEqual(recovered["jarak_tren_detik"],60)
        self.assertEqual(recovered["gelombang_a"],1)
        p.reset(keep_tempo=True)
        p.observe(np.zeros((360,640,3),np.uint8),90.2)
        self.assertEqual(p.metrics(30)["tempo_rata"],80)
        self.assertNotIn("gelombang_a",p.metrics(30))

    def test_alternating_camera_views_do_not_lock_unrelated_colors(self):
        from unittest.mock import patch
        from player_tracker import PlayerTracker
        tracker = PlayerTracker()
        frame = np.zeros((360,640,3),np.uint8)
        red = [("Merah",100+i,100) for i in range(7)]
        blue = [("Biru",400+i,100) for i in range(7)]
        with patch("player_tracker.shirts") as detect:
            for i in range(16):
                detect.return_value = red if i%2 else blue
                tracker.observe(frame,i*.2)
            self.assertFalse(tracker.teams)
            detect.return_value = red+blue
            for i in range(4):
                tracker.observe(frame,4+i*.2)
            self.assertEqual(tracker.teams,("Biru","Merah"))

class CoverageAndWaveTests(unittest.TestCase):
    def setUp(self):
        self.p = MatchPatterns()
        self.p.reset(("Biru","Gelap"))

    def fill(self, runs, missing=0):
        for i in range(151):
            side = next((side for start,end,side in runs if start<=i<end),None)
            a = (0,0) if side is None else ((3,0) if side==0 else (0,3))
            m = Movement((5,6),a,a[::-1],(0,0),30,10,True)
            self.p.samples.append((.2*i,.2,None if i<=missing else m))
            self.p.tempo.append((.2*i,85))

    def test_low_coverage_never_classifies(self):
        self.fill([(85,94,0),(105,120,1),(130,150,0)],missing=85)
        self.assertEqual(self.p.summary(30)[0],"Data kurang")
        self.assertNotIn("intensitas",self.p.metrics(30))
        self.assertEqual(self.p.metrics(30)["tempo_rata"],85)

    def test_one_turn_only_is_not_open(self):
        self.fill([(10,25,0),(26,48,1)])
        state,a,b,_ = self.p.summary(30)
        self.assertEqual((state,a,b),("Data kurang",1,1))
        self.assertEqual(self.p.metrics(30)["pergantian"],1)

    def test_same_count_for_stats_and_classification(self):
        self.fill([(10,25,0),(26,48,1),(49,60,0)])
        state,a,b,_ = self.p.summary(30)
        data=self.p.metrics(30)
        self.assertEqual(state,"Data kurang")
        self.assertEqual((a,b),(data["gelombang_a"],data["gelombang_b"]))
        self.assertEqual((a,b),(2,1))

    def test_repeated_pressure_and_boundaries(self):
        self.fill([(90,100,1),(105,130,1)],missing=75)
        self.assertEqual(self.p.summary(30)[:3],("Data kurang",0,2))
        self.assertEqual([self.p.quality_label(v) for v in (49,50,70,85)],
                         ["Data kurang","Rendah","Cukup","Baik"])

    def test_gap_breaks_turns(self):
        self.fill([(10,25,0),(30,48,1),(49,60,0)])
        self.p.samples[26]=(5.2,0,None)
        self.assertEqual(self.p.metrics(30)["pergantian"],1)
        self.assertEqual(self.p.summary(30)[0],"Data kurang")


if __name__ == "__main__":
    unittest.main()
