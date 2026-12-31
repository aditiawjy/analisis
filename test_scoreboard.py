import base64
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

    def test_the_clock_stands_while_the_ball_is_out_of_play(self):
        """SVK-SVN, 67:17: five seconds of the match go by in one of play, but only one in three before a corner."""
        board = ScoreTracker()
        said = {}
        for k,reading in enumerate(("66:00","66:14","66:28","66:42","66:56","67:10","67:17","67:18","67:20","67:34")):
            board.observe_clock(reading,2.9*k)
            said[reading] = board.standing(2.9*k+.1)
        self.assertEqual([reading for reading,still in said.items() if still],["67:18","67:20"])
        board.observe_clock("67:35",29.)
        self.assertTrue(board.standing(32.))
        self.assertFalse(board.standing(33.5))          # not read for a while: nothing is known
        self.assertFalse(ScoreTracker().standing(0.))

    def test_a_letter_too_pale_to_be_read_is_filled_in(self):
        """ITA-UKR: the thin I was lost, and the team was called TA all the time."""
        crop = np.random.default_rng(1).integers(0,255,(15,27,3),np.uint8)
        for noisy,name in (("TA |","ITA"),("UK","UKR"),("CH",None),("XY",None)):    # CH may be CHE, CHI or CHN
            reader = BoardReader("tesseract")
            with patch("scoreboard_reader.read_text",return_value=noisy), \
                    patch("scoreboard_reader.read_code",return_value=noisy[:2]):
                values = [reader.read({"nama_1":crop},t).get("nama_1") for t in (0,2)]
            self.assertEqual(values,[None,name])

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
        board.expire_clock(7)
        self.assertEqual(board.shown_clock(),"~21:35")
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

    def test_a_goal_that_was_read_once_is_looked_at_again_at_once(self):
        """ITA-UKR 0-2: the board showed the goal for three seconds, then a replay hid it for 45."""
        board = ScoreTracker()
        def read(t,score,names=("ITA","UKR")):
            board.observe_board(dict(skor_1=score[0],skor_2=score[1],nama_1=names[0],nama_2=names[1]),t)
        for t in (0.,2.):
            read(t,(0,1))
        self.assertFalse(board.goal_seen_once(2.))
        read(4.,(0,2))
        self.assertEqual((board.score,board.last_goal_at),((0,1),None))      # one reading is not enough
        self.assertTrue(board.goal_seen_once(4.5))
        self.assertFalse(board.goal_seen_once(9.5))         # the board is gone: no hurry any more
        read(4.6,(0,2))
        self.assertEqual((board.score,board.last_goal_at),((0,2),4.6))
        self.assertFalse(board.goal_seen_once(4.7))
        read(7.,(1,3))                                      # two goals at a time are a misreading
        self.assertFalse(board.goal_seen_once(7.5))
        for t,names in ((9.,(None,None)),(11.,("PSG","OSA"))):      # perhaps the board of another match
            read(t,(0,3),names)
            self.assertFalse(board.goal_seen_once(t+.5))
        self.assertEqual(board.score,(0,2))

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


# The board with the letters BBC in CHE-LEI, on a 744x418 video.
ENGLISH = 744,418,38,28,"""
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAQDAwMDAgQDAwMEBAQFBgoGBgUFBgwICQcKDgwPDg4MDQ0PERYTDxAVEQ0NExoTFRcYGRkZDxIbHRsYHRYY
GRj/2wBDAQQEBAYFBgsGBgsYEA0QGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBj/wAARCAAeALQDASIAAhEB
AxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS
0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKz
tLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgEC
BAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpj
ZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6
/9oADAMBAAIRAxEAPwDybwX4P8deI/D13rWgfDew1CFpWijz5gjB2rxt84d8/pXT2Xwi8fapIx8RfC+1hMMYjgSMZQZOWIHmEjnv1rsPh54l1X4cfs+6
dLaS/a5dQ8Rpp4LEIYxJwWPDA9vy7V2ei/FTxDP8V9K8L3toJIr+O6YSySbShhQN08vJByMHPrxxXx2NzjH0684UYJxT/Q76UIvU8cuvgZ4mjAMfw1ty
hBDAq/JOPR/asmy+BXxDdzZj4TWCxMCBIjsD04z++r1y1+N/iu58ATeKYbFFEcVxKYfNA3JFI64DCI5Y7M4x0PWo/EP7Qt94etotR1rbZ2xhgaJ1cyvI
WhikbCiLC481RnPPPpXNSz7NVJw5F+A6lKK1jueOz/DLxT4OB1HVfhQkdtE22SZyZQO+cGYj9KdH/ZnzOnhHTcMcsI7XDH9cV76vjNviJ+zDd+MHBDSP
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"""


class EnglishBoardTests(unittest.TestCase):
    def setUp(self):
        width,height,x,y,text = ENGLISH
        part = cv2.imdecode(np.frombuffer(base64.b64decode(text),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
        self.frame = np.full((height,width,3),(60,110,40),np.uint8)
        self.frame[y:y+part.shape[0],x:x+part.shape[1]] = part

    @patch("scoreboard_reader.load_profile",return_value=None)
    @patch("scoreboard_reader.read_text",return_value="")
    @patch("scoreboard_reader.read_code",return_value="")
    @patch("scoreboard_reader.read_clock",return_value=None)
    def test_it_is_found_and_read_wherever_it_sits(self,*_):
        for down,right in ((0,0),(3,-4)):
            finder,reader = LayoutFinder(),BoardReader("tesseract")
            frame = np.roll(self.frame,(down,right),(0,1))
            for now in (10.,13.,16.):
                found = finder.probe(frame,finder.find(frame),reader.read_time)
                values = finder.accept(reader.read(found,now))
            self.assertEqual(finder.name,"inggris")
            self.assertEqual([values[k] for k in ("menit","skor_1","skor_2")],["63:55",0,0])
            self.assertTrue(text_room(found["nama_1"]) and text_room(found["nama_2"]))
            for teams,order in ((("Biru","Putih"),1),(("Putih","Biru"),-1),(("Merah","Putih"),None)):
                self.assertEqual(kit_reading(frame,finder.lock,teams,"inggris"),(order,True))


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

    def test_video_that_moved_is_read_again_at_once(self):
        """JUV - CHE and BEL - POL, 31 December 2026: no clock for a minute after the video area moved."""
        read = lambda crop:"73:42" if text_room(crop) else None
        def readings(told):
            finder,image,shifted = LayoutFinder(),self.board(0,0),self.board(-8,8)
            for clock in ("73:20","73:30","73:40"):
                finder.probe(image,finder.find(image),read)
                finder.accept({"menit":clock,"nama_1":"BEL","nama_2":"POL"})
            if told:
                finder.moved()
            for count in range(1,20):
                clock = read(finder.probe(shifted,finder.find(shifted),read).get("menit",np.zeros((9,9,3),np.uint8)))
                if finder.accept({"menit":clock,"nama_1":"BEL" if clock else None,"nama_2":"POL","skor_1":0}).get("skor_1")==0 and clock:
                    return count
        self.assertEqual(readings(True),1)
        self.assertGreater(readings(False) or 99,1)

    def test_board_is_found_again_after_any_replay(self):
        """Pictures of a replay had the right layout passed over, and nothing else fitted the board: it was never read again."""
        finder,board = LayoutFinder(),self.board(0,0)
        finder.skip = {"bertingkat","sebaris"}
        self.assertEqual(alignment(finder.find(board))[0],5)
        self.assertEqual((finder.name,finder.skip),("bertingkat",set()))
        self.assertEqual(finder.find(np.zeros_like(board)),{})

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
