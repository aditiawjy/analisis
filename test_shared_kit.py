from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

from ball_check import small_spots
from player_tracker import PlayerTracker, shirt_masks
from possession_tracker import PossessionTracker, Sample
from shared_kit import SharedKit
from vision_yolo import OfficialFilter


class SharedKitTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((360,640,3),(65,135,42),np.uint8)
        self.rows = [(x,150,18,36,.9) for x in range(100,450,50)]
        self.points = []
        for i,(x,y,w,h,_) in enumerate(self.rows):
            self.image[138:151,x-6:x+6] = (220,30,35) if i<6 else (245,150,25)
            self.image[151:159,x-6:x+6] = (222,222,222) if i<3 else (24,91,60) if i<6 else (25,25,25)
            if i<3:
                self.image[139:148,x-7:x-5] = 225
            self.points.append(("Merah" if i<6 else "Oranye",x,y))
        self.body = NS(generation=1,ids={(x,y):i for i,(_,x,y) in enumerate(self.points)},
                       sizes={(x,y):(18,36) for _,x,y in self.points},
                       pitch=NS(view=True,outline=None),keeper=None,shift=(0,0),
                       detect=Mock(return_value=self.points),other_kits={})

    def test_filter_before_lock(self):
        officials = OfficialFilter()
        blocked = officials.observe(self.image,self.rows,dict(enumerate(range(7))),
                                    shirt_masks(self.image),(),1,"Otomatis",True,None)
        self.assertEqual(blocked,{6})
        self.assertEqual(officials.excluded,{6})

    def test_official_cannot_reappear_after_one_red_frame(self):
        officials = OfficialFilter()
        def classify(t):
            return officials.observe(self.image,self.rows,dict(enumerate(range(7))),
                                     shirt_masks(self.image),(),t,"Otomatis",True,None)
        self.assertEqual(classify(1),{6})
        self.image[138:151,394:406] = (220,30,35)
        self.assertEqual(classify(1.1),{6})
        self.assertFalse(classify(2))

    def test_lock_and_follow(self):
        t = PlayerTracker()
        t.body = self.body
        for i in range(34):
            t.observe(self.image,i*.2)
        self.assertEqual(t.teams,("Merah/Hijau","Merah/Putih"))
        self.assertEqual(list(map(len,t.visible)),[3,3])
        self.assertNotIn((400,150),sum(t.visible,[]))

    def test_single_referee_cannot_lock(self):
        t = PlayerTracker()
        t.body = self.body
        self.image[151:159] = 220
        for i in range(42):
            t.observe(self.image,i*.2)
        self.assertFalse(t.teams)

    def test_no_stale_identity_after_cut(self):
        kit = SharedKit()
        teams = ("Merah/Hijau","Merah/Putih")
        self.assertEqual(len(kit.separate(self.points,self.body,self.image,teams,1)),6)
        self.image[151:159] = (70,140,50)
        self.assertEqual(len(kit.separate(self.points,self.body,self.image,teams,1.1)),6)
        self.body.generation += 1
        self.assertFalse(kit.separate(self.points,self.body,self.image,teams,1.2))

    def test_short_occlusion_cannot_swap_teams(self):
        kit = SharedKit()
        teams = ("Merah/Hijau","Merah/Putih")
        kit.separate(self.points,self.body,self.image,teams,1)
        self.image[151:159,94:106] = (24,91,60)
        first = kit.separate(self.points,self.body,self.image,teams,1.1)
        self.assertFalse(any(x==100 for _,x,y in first))
        self.image[151:159,94:106] = 220
        self.assertIn(("Merah/Putih",100,150),kit.separate(self.points,self.body,self.image,teams,1.2))

    def test_same_shorts_and_contrasting_socks(self):
        kit = SharedKit()
        self.image[151:159] = 225
        for i,(_,x,y) in enumerate(self.points[:6]):
            self.image[159:165,x-5:x+5] = 225 if i<3 else 35
        teams = ("Merah/Kaki putih","Merah/Kaki gelap")
        found = kit.separate(self.points,self.body,self.image,(),1)
        self.assertEqual({c for c,x,y in found},set(teams))
        self.assertEqual(found,kit.separate(self.points,self.body,self.image,teams,1.1))

    def test_changed_carrier_needs_confirmation(self):
        p = PossessionTracker()
        players = [(0,100,120,(10,10)),(1,200,120,(12,10))]
        for t,identity,owner in [(1,4,-1),(1.1,4,0),(1.2,5,-1),(1.3,5,0)]:
            s = Sample(t,.1,True,True,absolute=10,lateral=10)
            p.assign(s,(10,10),players,1,{(100,120):identity})
            self.assertEqual(s.owner,owner)
            p.record(s)

    def test_small_highlight_at_far_touchline(self):
        self.image[90:92,310:312] = (125,125,125)
        self.assertTrue(any(abs(x-310)<2 and abs(y-90)<2 for x,y in small_spots(self.image)))

    def test_motion_filter_matches_reference(self):
        from monitor_video import blurred_gray
        rgb = np.random.default_rng(2).integers(0,256,(36,64,3),dtype=np.uint8)
        gray = (rgb.astype(np.int32) @ [77,150,29]) >> 8
        padded = np.pad(gray,10,mode="edge")
        ref = np.lib.stride_tricks.sliding_window_view(padded,(21,21)).sum(axis=(-1,-2))//441
        np.testing.assert_array_equal(blurred_gray(rgb,True),ref)
