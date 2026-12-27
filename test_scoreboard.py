import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from match_patterns import MatchPatterns
from monitor_video import AnalysisLogger, ReportClock, ScoreTracker, TempoTracker
from scoreboard_reader import BoardReader, FIELDS, LAYOUTS, LayoutFinder, alignment, board_crops, load_profile, match_digit, normalized, parse_clock
from scoreboard_reader import alignment, kit_order, kit_reading, read_clock, text_room


class BoardTests(unittest.TestCase):
    def test_midgame_switch_after_break_without_reliable_clock(self):
        board = ScoreTracker()
        board.names,board.score = ("ITA","MEX"),(1,1)
        board.expire_clock(10,True)
        row = dict(nama_1="CRO",nama_2="WAL",skor_1=1,skor_2=0)
        self.assertFalse(board.observe_board(row,12))
        self.assertTrue(board.observe_board(row,14))
        self.assertEqual((board.names,board.score),(("CRO","WAL"),(1,0)))
        self.assertFalse(board.observe_board(row,16))

    def test_resync_does_not_invent_goals(self):
        b = ScoreTracker()
        b.names,b.score = ("ITA","MEX"),(4,0)
        for i in range(3):
            b.observe_board(dict(nama_1="ITA",nama_2="MEX",skor_1=1,skor_2=1,menit="37:12"),i*2)
        self.assertEqual(b.score,(1,1))
        self.assertEqual(b.recent_goals(),0)

    def test_narrow_score_with_white_divider(self):
        reader = BoardReader(None)
        crop = np.zeros((16,13,3),np.uint8)
        crop[:,0] = 220
        crop[4:12,8:10] = 225
        crop[5,7] = 200
        reader.read({"skor_1":crop},0)
        self.assertEqual(reader.read({"skor_1":crop},2)["skor_1"],1)

    @patch("scoreboard_reader.read_text",side_effect=["7:53","57:53","57:53"])
    def test_clipped_minutes_retry_with_other_contrast(self,ocr):
        reader = BoardReader("ocr")
        result = reader.read({"menit":np.ones((10,20,3),np.uint8)},0,57*60+40)
        self.assertEqual(result["menit"],"57:53")

    def test_reject_spurious_clock_jump_then_reacquire(self):
        board = ScoreTracker()
        for t,reading in [(0,"57:40"),(2,"57:53"),(4,"60:48"),(6,"08:20")]:
            board.observe_clock(reading,t)
        self.assertEqual(board.clock,"57:53")
        board.observe_clock("58:42",10)
        self.assertEqual(board.clock,"58:42")

    def test_colour_strip_beside_the_name_is_not_a_letter(self):
        # POL-NOR: "POL |" was refused for two minutes.
        crop = np.random.default_rng(1).integers(0,255,(13,26,3),np.uint8)
        for noisy in ("POL |","POL. |","POL,","| POL"):
            reader = BoardReader("tesseract")
            with patch("scoreboard_reader.read_text",return_value=noisy):
                first = reader.read({"nama_1":crop},0)
                second = reader.read({"nama_1":crop},2)
            self.assertEqual((first.get("nama_1"),second.get("nama_1")),(None,"POL"))

    def test_known_club_wins_over_a_misread_letter(self):
        reader = BoardReader("tesseract")
        self.assertEqual([reader.vote_name("nama_1",t) for t in ("PSS","PSG","PSS","PSS")],[None,None,"PSG","PSG"])

    def test_eight_read_as_three_keeps_the_clock(self):
        board = ScoreTracker()
        for t in range(0,40,2):
            board.observe_clock(f"82:{t:02d}",t)
        for t in range(48,60,2):
            board.observe_clock(f"33:{t-46:02d}",t)
        self.assertEqual(board.clock,"83:12")
        board.observe_clock("83:16",60)
        self.assertEqual(board.clock,"83:16")

    def test_wrong_start_does_not_hold_the_clock_forever(self):
        board = ScoreTracker()
        for t in range(0,6,2):
            board.observe_clock(f"33:{t:02d}",t)
        for t in range(6,40,2):
            board.observe_clock(f"83:{t:02d}",t)
        self.assertEqual(board.clock,"83:38")

    def test_mapping_requires_consensus_and_respects_manual_override(self):
        board = ScoreTracker()
        board.names = ("GER","UKR")
        p = MatchPatterns()
        p.tracker.teams = ("Kuning","Putih")
        for order in (1,-1,-1):
            board.observe_kits(p.tracker.teams,order)
        self.assertIsNone(board.team_order(p))
        board.observe_kits(p.tracker.teams,-1)
        self.assertEqual(board.team_order(p),-1)
        p.board_order = 1
        self.assertEqual(board.team_order(p),1)
        p.board_order = None
        board.reset()
        self.assertIsNone(board.team_order(p))

    def test_unreadable_strip_keeps_earlier_votes(self):
        board = ScoreTracker()
        board.names = ("GER","POL")
        p = MatchPatterns()
        p.tracker.teams = ("Merah","Putih")
        for order in (-1,None,-1,None,-1):
            board.observe_kits(p.tracker.teams,order)
        self.assertEqual(board.team_order(p),-1)

    def test_pale_strips_of_a_small_video(self):
        # Colours measured on a 681x383 video of GER-POL.
        profile = {"nama_1":(.1284,.0393,.1611,.073),"skor_1":(.1695,.0393,.1863,.073),
                   "nama_2":(.1284,.0768,.1611,.1086),"skor_2":(.1695,.0768,.1863,.1086)}
        def board(*strips,rows=((21,29),(29,35))):
            image = np.full((383,681,3),(80,140,50),np.uint8)
            image[15:42,87:113] = 245
            image[15:42,113:128] = 22
            image[15:42,112] = 146
            for (top,bottom),color in zip(rows,strips):
                image[top:bottom,111] = color
            return image
        grey,red,blue = (107,104,102),(123,101,102),(100,104,124)
        teams = ("Merah","Putih")
        self.assertEqual(kit_order(board(grey,red),profile,teams),-1)
        self.assertEqual(kit_order(board(red,grey),profile,teams),1)
        self.assertFalse(kit_reading(board(red,grey),profile,teams)[1])
        bold = board(red,grey)
        bold[15:28,110:115],bold[28:42,110:115] = (235,235,235),(200,30,30)
        self.assertEqual(kit_reading(bold,profile,teams),(-1,True))
        self.assertEqual(kit_order(board(red,blue),profile,("Biru","Merah")),-1)
        for strips in ((grey,grey),(red,red),(grey,blue)):
            self.assertIsNone(kit_order(board(*strips),profile,teams))
        self.assertIsNone(kit_order(board(grey,red),profile,("Gelap","Putih")))
        # CZE-ITA: paler still, at the outer ends of the board.
        ends = (15,21),(36,42)
        self.assertEqual(kit_order(board((132,119,123),(105,110,104),rows=ends),profile,teams),1)
        self.assertIsNone(kit_order(board((121,119,120),(108,110,106),rows=ends),profile,teams))

    def test_strips_below_the_names_of_a_club_match(self):
        # Colours measured on an 810x456 video of ATM-OSA.
        profile = normalized("eropa")
        def board(first,second,down=0):
            image = np.full((456,810,3),(90,130,30),np.uint8)
            image[35+down:55+down,40:235] = (12,25,43)
            image[52+down:54+down,95:131] = first
            image[52+down:54+down,184:235] = second
            return image
        red,blue,panel = (118,74,80),(12,29,71),(12,25,43)
        for down in (0,2):
            self.assertEqual(kit_order(board(red,blue,down),profile,("Biru","Merah"),"eropa"),-1)
            self.assertEqual(kit_order(board(blue,red,down),profile,("Biru","Merah"),"eropa"),1)
        # A shirt colour that is not on the board proves nothing.
        self.assertIsNone(kit_order(board(red,blue),profile,("Hijau","Merah"),"eropa"))
        self.assertIsNone(kit_order(board(red,blue),profile,("Merah","Putih"),"eropa"))
        self.assertIsNone(kit_order(board(panel,panel),profile,("Biru","Merah"),"eropa"))

    @patch("scoreboard_reader.load_profile",return_value=None)
    def test_find_shifted_layouts_and_drop_missing_board(self,_):
        for name,layout in LAYOUTS.items():
            with self.subTest(layout=name):
                finder = LayoutFinder()
                image = np.full((534,950,3),(50,140,40),np.uint8)
                for x,y,u,v in layout.values():
                    image[y:v,x+8:u+8] = 25
                    image[y+4:v-4,(x+u)//2+7:(x+u)//2+10] = 240
                crops = finder.find(image)
                self.assertEqual(set(crops),set(FIELDS))
                self.assertEqual(finder.quality(crops),5)
                image[:] = (50,140,40)
                self.assertFalse(finder.find(image))
                self.assertFalse(finder.find(image))
                self.assertIsNone(finder.lock)

    @patch("scoreboard_reader.load_profile",return_value=None)
    def test_board_that_moved_is_found_by_its_missing_score(self,_):
        # CRO-USA: the video moved, the clock went on reading, the score never did.
        def picture(down):
            image = np.full((534,950,3),(50,140,40),np.uint8)
            for x,y,u,v in LAYOUTS["bertingkat"].values():
                image[y+down:v+down,x:u] = 25
                image[y+4+down:v-4+down,(x+u)//2-2:(x+u)//2+2] = 240
            return image
        finder = LayoutFinder()
        finder.name,finder.lock = "bertingkat",dict(finder.profiles["bertingkat"])
        full = dict(nama_1="CRO",nama_2="USA",skor_1=0,skor_2=0)
        for t in range(4):
            finder.accept(dict(full,menit=f"50:{10*t:02d}"))
        before,image = finder.lock,picture(8)
        read = Mock(return_value="51:00")
        crops = board_crops(image,finder.lock)
        for t in range(3):
            finder.accept(dict(nama_1="CRO",menit=f"51:{10*t:02d}"))
            self.assertIs(finder.probe(image,crops,read),crops)
        finder.accept(dict(menit="51:30"))
        found = finder.probe(image,crops,read)
        self.assertGreater(finder.lock["skor_1"][1],before["skor_1"][1])
        self.assertGreater(alignment(found)[1],alignment(crops)[1])
        # It keeps the place when the clock does not read there, and does not search each time.
        moved = finder.lock
        finder.lock,finder.blind = before,8
        self.assertIs(finder.probe(image,crops,Mock(return_value=None)),crops)
        finder.blind = 9
        self.assertIs(finder.probe(image,crops,read),crops)
        self.assertIs(finder.lock,before)
        finder.lock = moved
        finder.accept(dict(full,menit="51:40"))
        self.assertEqual(finder.blind,0)

    def test_clock_estimate_short_and_never_crosses_half_time(self):
        board = ScoreTracker()
        for t in range(0,8,2):
            board.observe_clock(f"21:{t*5:02d}",t)
        board.expire_clock(10)
        self.assertEqual(board.shown_clock(),"~21:50")
        self.assertEqual(board.clock,"21:30")
        board.expire_clock(11,paused=True)
        self.assertFalse(board.estimated)
        board.expire_clock(15)
        self.assertEqual(board.shown_clock(),"")
        board.reset()
        for t in range(0,8,2):
            board.observe_clock(f"44:{20+t*5:02d}",t)
        board.expire_clock(10)
        self.assertFalse(board.estimated)

    def test_new_names_alone_do_not_reset_the_match(self):
        board = ScoreTracker()
        board.names = ("ABC","DEF")
        board.observe_clock("86:00",0)
        board.observe_clock("86:10",2)
        values = dict(nama_1="ITA",nama_2="ESP",skor_1=0,skor_2=0)
        self.assertFalse(board.observe_board(values,4))
        self.assertEqual(board.names,("ABC","DEF"))
        self.assertFalse(board.observe_board(dict(values,menit="00:05"),6))
        self.assertTrue(board.observe_board(dict(values,menit="00:15"),8))
        self.assertEqual((board.names,board.clock),(("ITA","ESP"),"00:15"))

    def test_interval_history_survives_new_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"game.csv"
            with AnalysisLogger(path) as logger:
                clock = ReportClock(MatchPatterns(),TempoTracker(),logger,0)
                clock.tick(15)
                clock.next_match(TempoTracker(),21)
                clock.tick(36)
                self.assertEqual(len(clock.history),1)
            with (Path(tmp)/"game_15s.csv").open(encoding="utf8") as f:
                self.assertEqual([(r["laga"],r["detik"]) for r in csv.DictReader(f)],[("1","15"),("2","15")])

    def test_digit_templates_reject_ambiguous_match(self):
        image = np.zeros((28,20),np.uint8)
        cv2.putText(image,"7",(0,24),cv2.FONT_HERSHEY_SIMPLEX,.9,255,2)
        self.assertEqual(match_digit(image,{7:image}),7)
        self.assertIsNone(match_digit(image,{1:image,7:image}))

    def test_name_vote_requires_confirmed_full_code(self):
        r = BoardReader("ocr")
        self.assertIsNone(r.vote_name("nama_1","TA"))
        self.assertIsNone(r.vote_name("nama_1","TA"))
        self.assertIsNone(r.vote_name("nama_1","ITA"))
        self.assertEqual(r.vote_name("nama_1","1TA"),"ITA")

    def test_profile_and_no_board(self):
        frame = np.full((454,802,3),(45,130,60),dtype=np.uint8)
        self.assertFalse(board_crops(frame))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"board.json"
            path.write_text(json.dumps(dict.fromkeys(FIELDS,[.1,0,.2,.1])))
            self.assertEqual(board_crops(frame,load_profile(path))["nama_1"].shape,(45,80,3))
            path.write_text('{"menit": [0,0,2,1]}')
            self.assertIsNone(load_profile(path))

    def test_clock_requires_chain_and_expires(self):
        board = ScoreTracker()
        self.assertIsNone(parse_clock("58:69"))
        self.assertIsNone(parse_clock("131:20"))
        board.observe_clock(parse_clock("5807"))
        self.assertIsNone(board.clock)
        board.observe_clock(parse_clock("58:19"))
        board.observe_clock("08:30")
        self.assertEqual(board.clock,"58:19")
        board.expire_clock(board.clock_seen+9)
        self.assertIsNone(board.clock)

    @patch("scoreboard_reader.read_text",side_effect=["AAA","ABC","ABC","DEF","DEF"])
    def test_confirm_cache_and_change(self,ocr):
        reader = BoardReader("tesseract")
        frame = np.zeros((15,40,3),np.uint8)
        self.assertFalse(reader.read({"nama_1":frame},0))
        self.assertFalse(reader.read({"nama_1":frame},2))
        self.assertEqual(reader.read({"nama_1":frame},4)["nama_1"],"ABC")
        self.assertEqual(reader.read({"nama_1":frame},6)["nama_1"],"ABC")
        self.assertEqual(ocr.call_count,3)
        self.assertFalse(reader.read({"nama_1":frame+200},8))
        self.assertEqual(reader.read({"nama_1":frame+200},10)["nama_1"],"DEF")

    def test_score_change_does_not_duplicate_goal(self):
        board = ScoreTracker()
        for goals in (0,0,1,1,1,9,9):
            board.observe_board(dict(skor_1=goals,skor_2=0))
        self.assertEqual(board.score,(1,0))
        self.assertEqual(board.recent_goals(),1)

    def test_scoreboard_order_independent_of_field_direction(self):
        board = ScoreTracker()
        board.names = ("ABC","XYZ")
        board.manual_names = ("","DEF")
        p = MatchPatterns()
        p.configure_sides("Merah","Putih","Kiri")
        p.board_order = -1
        p.swap()
        clock = ReportClock(p,TempoTracker(),Mock(),0,board)
        clock.tick(15)
        row = clock.history[0]
        self.assertEqual((row["tim_a"],row["tim_b"]),("DEF","ABC"))
        self.assertEqual(row["warna_a"],"Merah")
        self.assertEqual(p.tracker.teams,("Merah","Putih"))


class LayoutTrustTests(unittest.TestCase):
    def test_clock_chooses_between_layouts(self):
        rng = np.random.default_rng(1)
        frame = rng.integers(0,255,(534,950,3),np.uint8)
        finder = LayoutFinder()
        crops = finder.find(frame)
        self.assertEqual(finder.name,"bertingkat")
        right = board_crops(frame,normalized("efootball"))["menit"]
        found = finder.probe(frame,crops,lambda crop:np.array_equal(crop,right))
        self.assertEqual(finder.name,"efootball")
        self.assertTrue(np.array_equal(found["menit"],right))
        finder.clocks = 1
        self.assertIs(finder.probe(frame,crops,lambda crop:self.fail()),crops)

    def test_layout_without_clock_is_skipped_and_never_reports_a_score(self):
        finder = LayoutFinder()
        finder.name,finder.lock = "bertingkat",{}
        for _ in range(3):
            self.assertEqual(finder.accept({"menit":None,"skor_1":0,"skor_2":7,"nama_1":"PC"}),{"menit":None})
        self.assertIn("bertingkat",finder.skip)
        finder.name = "efootball"
        finder.accept({"menit":"65:00","skor_1":0})
        self.assertEqual(finder.accept({"menit":"65:09","skor_1":0})["skor_1"],0)


class AlignmentTests(unittest.TestCase):
    def board(self,dx,dy):
        image = np.full((534,950,3),(50,140,40),np.uint8)
        for key,(x,y,u,v) in LAYOUTS["bertingkat"].items():
            x,y,u,v = x+dx,y+dy,u+dx,v+dy
            back,ink = (25,235) if key.startswith("skor") else (235,25)
            image[y:v,x:u] = back
            half = 3 if key.startswith("skor") else 10
            image[y+5:v-5,(x+u)//2-half:(x+u)//2+half:3] = ink
        return image

    def test_board_off_by_a_few_pixels_is_centred_before_reading(self):
        image = self.board(-4,8)
        finder = LayoutFinder()
        crops = finder.find(image)
        found = finder.probe(image,crops,lambda crop:"73:42" if text_room(crop) else None)
        self.assertEqual(finder.name,"bertingkat")
        self.assertTrue(finder.fitted)
        self.assertEqual(alignment(found)[0],5)
        self.assertLessEqual(abs(finder.lock["menit"][1]*534-29),2)
        # The place is remembered for after a replay.
        finder.accept({"menit":"73:42"})
        finder.accept({"menit":"73:52"})
        self.assertEqual(finder.profiles["bertingkat"],finder.lock)

    def test_cut_text_has_no_room(self):
        crop = np.full((16,40,3),235,np.uint8)
        crop[5:11,10:30:3] = 25
        self.assertGreater(text_room(crop),0)
        self.assertEqual(text_room(crop[7:]),0)
        self.assertEqual(text_room(np.full((16,40,3),90,np.uint8)),0)

    def read(self,texts,last=None):
        with patch("scoreboard_reader.read_text",side_effect=texts) as ocr:
            return read_clock("ocr",np.zeros((15,40,3),np.uint8),last),ocr.call_count

    def test_clock_needs_agreement_and_prefers_soft_digits(self):
        self.assertEqual(self.read(["74:13","74:13"]),("74:13",2))
        self.assertEqual(self.read(["7501","78:01","",""])[0],"75:01")
        self.assertEqual(self.read(["7348","73:46","73:46"])[0],"73:46")
        self.assertEqual(self.read(["75:01","78:01","","78:01"],74*60+58)[0],"75:01")
        self.assertEqual(self.read(["",""]),(None,2))


class RegressionTests(unittest.TestCase):
    def test_goal_still_counted_after_persistent_drift(self):
        import numpy as np
        from monitor_video import ScoreChangeDetector
        def frame(left=0, drift=0):
            gray = np.zeros((20, 100))
            gray[:, :left] = 255
            gray[0:int(drift*20), :] = 255
            return gray
        detector = ScoreChangeDetector()
        for now in range(6):
            detector.observe(frame(), now)
        for now in range(6, 14):  # noise 5% pada kedua sisi
            detector.observe(frame(drift=.05), now)
        self.assertEqual(detector.score, (0, 0))
        for now in range(14, 22):
            detector.observe(frame(left=15, drift=.05), now)
        self.assertEqual(detector.score, (1, 0))

    def test_report_names_pause_reason(self):
        from match_patterns import MatchPatterns
        patterns = MatchPatterns()
        patterns.quality.extend((i*.25, False, False, False, "Gambar diam") for i in range(1, 61))
        row = patterns.report_15(15)
        self.assertEqual(row["pola"], "JEDA")
        self.assertTrue(row["alasan_jeda"].startswith("Gambar diam"))
        self.assertIn("Gambar diam", row["kesimpulan"])

    def test_ffmpeg_error_is_reported(self):
        from monitor_video import StreamFrameReader
        reader = StreamFrameReader("tidak-ada.mp4", is_live=False)
        try:
            reader._thread.join(timeout=15)
            self.assertTrue(reader.ended)
            self.assertIn("tidak-ada.mp4", reader.error)
        finally:
            reader.close()


class ClockPaceTests(unittest.TestCase):
    def test_clock_runs_on_after_crawling_in_replays(self):
        from monitor_video import ScoreTracker
        board = ScoreTracker()
        # WAL-BEL, 27 December: seconds of watching and the minute on the board.
        for now,clock in ((0,"79:07"),(2.6,"79:22"),(5.7,"79:38"),(8.8,"79:56"),(29.6,"80:28"),(32.2,"80:42"),(40.8,"80:58"),
                          (47.1,"81:04"),(49.9,"81:07"),(53.4,"81:20"),(56.4,"81:37"),(59.7,"81:56"),(62,"82:08"),(65.3,"82:27")):
            board.observe_clock(clock,100+now)
            if now:
                self.assertEqual(board.clock,clock)

    def test_lone_wrong_minute_is_still_refused(self):
        from monitor_video import ScoreTracker
        board = ScoreTracker()
        for i in range(8):
            board.observe_clock(f"60:{i*6:02d}",100+i)
        board.observe_clock("63:30",108)
        self.assertEqual(board.clock,"60:42")


if __name__ == "__main__":
    unittest.main()
