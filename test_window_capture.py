import unittest
import sys
from collections import Counter
from types import SimpleNamespace as NS

import mss
import numpy as np

from match_patterns import MatchPatterns
from player_tracker import PlayerTracker
from window_capture import VideoSource

AREA = dict(left=100,top=100,width=320,height=180)


class FakeDesktop:
    """Window 1 shows a moving pitch, window 2 a dark terminal."""
    def __init__(self):
        self.stuck = False
        self.top,self.rects,self.small,self.n = 1,{1:(0,0,800,600),2:(0,0,800,600)},False,0

    def at(self,x,y):
        return self.top

    def own(self,window):
        return False

    def exists(self,window):
        return window in self.rects

    def minimized(self,window):
        return self.small

    def rect(self,window):
        return self.rects[window]

    def restore_behind(self,window):
        self.small = self.stuck

    def lower(self,window):
        pass

    def windows(self):
        return list(self.rects)

    def picture(self,window):
        self.n += 1
        image = np.full((600,800,4),20,np.uint8)
        if window==1:
            image[:,:,:3] = 40,120+self.n%50,50
        return image


class SpeedTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform=="win32","only Windows has saving cores to avoid")
    def test_windows_accepts_the_wish_for_full_speed(self):
        from window_capture import full_speed
        self.assertIs(full_speed(),True)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.desktop = FakeDesktop()
        screen = NS(grab=lambda r:self.desktop.picture(self.desktop.top)[
            r["top"]:r["top"]+r["height"],r["left"]:r["left"]+r["width"]])
        self.source = VideoSource(screen,AREA,self.desktop)

    def run_for(self,start,seconds):
        for i in range(int(seconds/.35)):
            self.source.follow(start+i*.35)
            image = self.source.grab(AREA)
        return image

    def test_covered_window_is_still_read(self):
        self.run_for(0,5)
        self.assertEqual(self.source.target,1)
        self.desktop.top = 2
        image = self.run_for(5,3)
        self.assertTrue(self.source.covered)
        self.assertGreater(image[50,50,1],100)

    def test_match_behind_other_window_is_found_at_start(self):
        self.desktop.top = 2
        self.run_for(0,4)
        self.assertEqual((self.source.target,self.source.covered),(1,True))

    def test_moved_window_is_followed_and_resized_one_released(self):
        self.run_for(0,5)
        self.desktop.rects[1] = (30,40,830,640)
        self.run_for(5,1)
        self.assertEqual(self.source.offset,(30,40))
        self.desktop.rects[1] = (30,40,700,640)
        self.source.follow(20)
        self.assertIsNone(self.source.target)

    def test_minimized_window_is_reopened_behind(self):
        self.run_for(0,5)
        self.desktop.small,self.desktop.top = True,2
        self.source.follow(20)
        image = self.run_for(20.4,1)
        self.assertEqual((self.source.problem,self.source.target),("",1))
        self.assertGreater(image[50,50,1],100)

    def test_minimized_window_reports_a_problem(self):
        self.run_for(0,5)
        self.desktop.stuck = True
        self.desktop.small = True
        self.source.follow(20)
        self.assertIn("diperkecil",self.source.problem)

    def test_window_covered_between_checks_is_not_misread(self):
        self.run_for(0,5)
        self.desktop.top = 2
        self.assertGreater(self.source.grab(AREA)[50,50,1],100)
        self.source.covered = False
        self.desktop.small = True
        with self.assertRaises(mss.ScreenShotError):
            self.source.grab(AREA)

    def test_blank_covered_window_is_reported(self):
        self.run_for(0,5)
        self.desktop.top = 2
        self.desktop.picture = lambda window:np.full((600,800,4),5,np.uint8)
        self.source.grab(AREA)
        self.assertIn("buka_saba",self.source.problem)

    def test_launcher_keeps_covered_video_running(self):
        import buka_saba
        line = buka_saba.command("chrome.exe","https://contoh.test")
        self.assertIn("--disable-backgrounding-occluded-windows",line)
        self.assertTrue(line[1].startswith("--user-data-dir="))
        self.assertEqual(line[-1],"https://contoh.test")

    def test_unreadable_window_is_released(self):
        self.run_for(0,5)
        self.source.failed = 5.
        self.source.follow(8.)
        self.assertEqual(self.source.target,1)
        self.source.follow(11.)
        self.assertIsNone(self.source.target)
        self.assertIsNone(self.source.last)

    def test_blocked_time_is_a_pause(self):
        p = MatchPatterns()
        for i in range(51):
            p.observe_blocked(i*.3)
        r = p.report_15(15.)
        self.assertEqual(r["pola"],"JEDA")
        self.assertIn("Video tidak terlihat",r["alasan_jeda"])

    def test_no_match_anywhere(self):
        self.desktop.top = 2
        del self.desktop.rects[1]
        self.run_for(0,12)
        self.assertIsNone(self.source.target)
        self.assertTrue(self.source.notice)


class KitTests(unittest.TestCase):
    def tracker(self,counts,others,seconds=20):
        t = PlayerTracker()
        t.teams = ("Biru","Putih")
        t.body = NS(other_kits=others)
        for i in range(seconds*6):
            t.check_kits(Counter(counts),i/6)
        return t

    def test_wrong_colours_are_noticed(self):
        self.assertEqual(self.tracker({"Putih":5},{"Kuning":6}).mismatch,("Biru","Kuning"))

    def test_correct_colours_are_kept(self):
        self.assertFalse(self.tracker({"Putih":5,"Biru":6},{"Gelap":4}).mismatch)
        self.assertFalse(self.tracker({"Putih":5},{"Gelap":1}).mismatch)
        self.assertFalse(self.tracker({"Putih":5},{"Kuning":6},5).mismatch)

    def test_other_team_read_in_changing_colours(self):
        def check(seconds,others,counts={"Putih":2}):
            t = PlayerTracker()
            t.teams = ("Biru","Putih")
            t.body = NS()
            for i in range(seconds*6):
                t.body.other_kits = others[i//6%len(others)]
                t.check_kits(Counter(counts),i/6)
            return t.mismatch
        mixed = {"Merah":4},{"Oranye":3,"Merah":1},{"Kuning":4}
        self.assertEqual(check(30,mixed)[0],"Biru")
        self.assertFalse(check(15,mixed))
        self.assertFalse(check(30,mixed,{"Putih":4,"Biru":2}))
        self.assertFalse(check(30,({"Merah":2,"Kuning":1},),{"Putih":4}))

    def test_no_lock_without_pitch_lines(self):
        t = PlayerTracker()
        t.voting = 0,9
        self.assertTrue(t.on_field(9))
        t.body = NS()
        self.assertFalse(t.on_field(9))
        t.lines_seen = 5
        self.assertTrue(t.on_field(9))
        self.assertFalse(t.on_field(4))

    def test_reset_unlocks_automatic_teams(self):
        p = MatchPatterns()
        p.tracker.teams = ("Biru","Putih")
        p.tracker.mismatch = ("Biru","Kuning")
        p.tracker.observe = lambda *_:None
        p.observe(np.zeros((360,640,3),np.uint8),1.)
        self.assertEqual(p.tracker.teams,())


class PageDesktop(FakeDesktop):
    """A dark page whose player sits somewhere else than the chosen area."""
    def __init__(self,box):
        super().__init__()
        self.box = box
        self.rects = {1:(40,20,840,620),2:(0,0,900,700)}
        self.random = np.random.default_rng(3)

    def picture(self,window):
        image = np.full((600,800,4),25,np.uint8) if window==1 else np.full((700,900,4),240,np.uint8)
        if window==1:
            x,y,w,h = self.box
            image[y:y+h,x:x+w,:3] = self.random.integers(-14,15,(h,w,1))+np.int16([45,130,55])
        return image


class LocateTests(unittest.TestCase):
    BOX = 210,90,480,270

    def source(self,box=BOX):
        self.desktop = PageDesktop(box)

        def grab(r):
            left,top = self.desktop.rects[self.desktop.top][:2]
            return self.desktop.picture(self.desktop.top)[r["top"]-top:r["top"]-top+r["height"],r["left"]-left:r["left"]-left+r["width"]]
        self.area = dict(left=100,top=60,width=480,height=270)
        return VideoSource(NS(grab=grab),self.area,self.desktop)

    def follow(self,source,start,seconds):
        for i in range(int(seconds/.35)):
            source.follow(start+i*.35)
            source.grab(self.area)

    def frame(self):
        return tuple(self.area[k] for k in ("left","top","width","height"))

    def test_shifted_video_is_found_even_when_covered(self):
        source = self.source()
        self.desktop.top = 2
        self.follow(source,0,20)
        self.assertEqual(source.target,1)
        self.assertTrue(source.covered)
        self.assertEqual(self.frame(),(250,110,480,270))

    def test_player_moved_on_the_page_after_the_lock(self):
        source = self.source()
        self.follow(source,0,20)
        self.desktop.box = 150,200,480,270
        self.follow(source,20,60)
        self.assertEqual(self.frame(),(190,220,480,270))

    def test_analysis_waits_for_the_measured_frame(self):
        source = self.source((90,60,480,270))
        self.area.update(left=100,top=60)
        early = False
        for i in range(60):
            source.follow(i*.35)
            source.grab(self.area)
            if source.target and source.settled:
                break
            early = early or source.target is not None
        self.assertTrue(early)
        self.assertEqual(self.frame(),(130,80,480,270))

    def test_border_of_the_page_beside_the_video(self):
        source = self.source()
        plain = self.desktop.picture

        def bordered(window):
            image = plain(window)
            if window==1:
                x,y,w,h = self.desktop.box
                video = image[y:y+h,x:x+w].copy()
                image[:] = 235
                image[y:y+h+5,x:x+w+9] = 60
                image[y:y+h,x:x+w] = video
            return image
        self.desktop.picture = bordered
        self.follow(source,0,20)
        self.assertEqual(self.frame(),(250,110,480,270))

    def test_quiet_stands_at_the_top_belong_to_the_video(self):
        """CRO-NOR, 27 December: plain grey stands above the boards, and the box lost seven rows."""
        source = self.source()
        plain = self.desktop.picture
        noise = np.random.default_rng(3)

        def stands(window):
            image = plain(window)
            if window==1:
                x,y,w,h = self.desktop.box
                image[y:y+7,x:x+w] = 150
                few = noise.random((7,w))<.05
                image[y:y+7,x:x+w][few] = 120
            return image
        self.desktop.picture = stands
        self.follow(source,0,60)
        self.assertEqual(self.frame(),(250,110,480,270))

    def test_dark_stands_beside_a_dark_page_belong_to_the_video(self):
        """BIH-NGA, 30 December: the boards below dark stands passed for the top, up to 11 rows too low."""
        from window_capture import find_video
        self.source()
        plain = self.desktop.picture
        noise = np.random.default_rng(3)

        def stands(window):
            image = plain(window)
            x,y,w,h = self.desktop.box
            image[y:y+11,x:x+w,:3] = 26+noise.integers(-9,10,(11,w,1))
            image[y+h:y+h+6,x:x+w] = 10         # black strip of the page below the video
            return image
        for _ in range(8):
            found = find_video([stands(1) for _ in range(6)])
            self.assertLessEqual(np.abs(np.subtract(found,self.BOX)).max(),1)

    def test_header_of_a_scrolled_page_hides_the_top(self):
        """BAR-RSO, 30 December: 21 rows were hidden, the box came out too small and no name was read."""
        from window_capture import find_video
        self.source()
        plain = self.desktop.picture

        def scrolled(window):
            image = plain(window)
            x,y,w,h = self.desktop.box
            image[:y+hidden] = 40
            return image
        for hidden in (15,40):
            found = find_video([scrolled(1) for _ in range(6)])
            self.assertLessEqual(np.abs(np.subtract(found,self.BOX)).max(),2)

    def test_one_side_cut_off_is_no_new_frame(self):
        cut = VideoSource.cut_off
        self.assertTrue(cut((200,157,681,376),(200,150,681,383)))
        self.assertFalse(cut((200,150,681,383),(200,150,690,388)))      # a border on two sides
        self.assertFalse(cut((200,150,681,383),(200,150,681,390)))      # the present one was wrong
        self.assertFalse(cut((200,250,681,383),(200,150,681,383)))      # scrolled

    def test_area_a_little_too_large_is_corrected(self):
        source = self.source()
        self.follow(source,0,20)
        self.area.update(width=489,height=275)
        self.follow(source,20,60)
        self.assertEqual(self.frame(),(250,110,480,270))

    def test_other_areas_move_along(self):
        source = self.source()
        self.follow(source,0,20)
        self.assertEqual(source.translate(dict(left=110,top=70,width=50,height=20)),
                         dict(left=260,top=120,width=50,height=20))

    def test_still_page_or_still_photo_is_not_a_video(self):
        from window_capture import find_video
        self.source()
        photo = self.desktop.picture(1)
        self.assertIsNone(find_video([photo]*6))
        self.assertIsNone(find_video([self.desktop.picture(2)]*6))


class DelayTests(unittest.TestCase):
    def test_next_picture_is_taken_when_it_is_due(self):
        from monitor_video import LiveCadence
        timer = LiveCadence()
        self.assertEqual(timer.delay(1,1.065),35)
        self.assertEqual(timer.delay(1.112,1.182),18)
        self.assertEqual(timer.delay(1.2,1.37),1)
        self.assertEqual(timer.delay(2,2.02),80)


if __name__ == "__main__":
    unittest.main()
