import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from match_patterns import MatchPatterns
from pitch_mapper import Projection
from saba_rating import ExtraAnalysis, Ratings


def picture(x):
    # Fixed pitch texture, one shirt and a blurred ball. Only the middle
    # frame contains the contact. The real ball classifier reads the pixels.
    im = np.full((360,640,3),(60,130,40),np.uint8)
    for u in range(10,630,45):
        for v in range(10,350,45):
            cv2.rectangle(im,(u,v),(u+4,v+3),(40,95,30),-1)
    cv2.rectangle(im,(308,156),(314,176),(180,30,20),-1)
    cv2.circle(im,(x,180),2,(247,247,245),-1,cv2.LINE_AA)
    return cv2.GaussianBlur(im,(7,7),1)


class ExtraTests(unittest.TestCase):
    def setUp(self):
        p = self.p = MatchPatterns()
        p.reset(("Merah","Putih"))
        f = p.form
        f.saba_active = True
        f.votes = [[40,0],[0,40]]
        i = f.index((4,"SILVA"),1)
        f.players[i]["sentuhan"] = 20
        f.changes.append((0,1,i))
        p.shots.done.append((.9,"a",16))
        p.results.results[.9,"a"] = "mental"
        p.tracker.body = NS(ball=NS(measured=True,discontinuity=False),
                            pitch=NS(view=Projection(300,180,0,10,92,34)))
        p.tracker.feet = lambda:[(1,311,180)]
        p.tracker.direction = 1
        self.reader = ExtraAnalysis()
        self.addCleanup(self.reader.close)

    def send(self,t,x,extras=()):
        self.p.tracker.body.ball.point = (x,180)
        self.reader.observe(self.p,t,picture(x),extras)

    def contact(self,x=300):
        self.send(1,292)
        self.send(1.08,295,[(1.04,cv2.cvtColor(picture(x),cv2.COLOR_RGB2BGR))])
        return self.reader.jobs[0].result(timeout=10)

    def roster(self):
        return self.p.form.roster(self.p.results.results)

    def test_live_bonus_only_once_and_reversible(self):
        ratings = Ratings()
        names = dict(a="AAA",b="BBB")
        ratings.update(self.roster(),names)
        contacts = self.contact()
        self.assertEqual(self.roster()[0]["mark"],6)
        self.send(1.8,290)
        self.assertEqual(self.roster()[0]["mark"],6.3)
        self.assertIn("blok tembakan",ratings.update(self.roster(),names))
        self.p.accept_extra_contacts(1.9,contacts)
        self.assertEqual(self.roster()[0]["did"]["blok"],1)
        self.assertEqual(len(self.p.shots.done),1)
        self.p.results.results[.9,"a"] = "ditepis"
        self.assertEqual(self.roster()[0]["did"]["blok"],0)

    def test_no_extra_no_bonus(self):
        self.send(1,292)
        self.send(1.08,295)
        self.send(1.8,290)
        self.assertFalse(self.p.form.blocks)

    def test_no_rebound(self):
        self.assertFalse(self.contact(294))

    def test_contact_and_rebound_only_in_extra_pictures(self):
        self.send(1,292)
        self.p.tracker.body.ball.measured = False
        extras = [(t,cv2.cvtColor(picture(x),cv2.COLOR_RGB2BGR))
                  for t,x in [(1.04,300),(1.08,295)]]
        self.send(1.12,0,extras)
        self.reader.jobs[0].result(timeout=10)
        self.send(1.8,0)
        self.assertEqual(self.roster()[0]["mark"],6.3)

    def test_shot_required(self):
        self.p.shots.done.clear()
        self.contact()
        self.send(1.8,290)
        self.assertFalse(self.p.form.blocks)

    def test_disabled_drops_completed_job(self):
        self.contact()
        self.p.form.saba_active = False
        self.send(1.8,290)
        self.assertFalse(self.reader.jobs)
        self.assertFalse(self.p.form.blocks)

    def test_new_match_ignores_previous_job(self):
        self.contact()
        self.p.reset(("Merah","Putih"))
        self.p.form.saba_active = True
        self.reader.observe(self.p,1.8,picture(290),[])
        self.assertFalse(self.reader.jobs)
        self.assertFalse(self.p.saba_blocks.pending)

    def test_wait_for_ocr(self):
        self.contact()
        self.p.unnamed.append([0,1.04])
        self.send(1.8,290)
        self.assertFalse(self.p.form.blocks)
        self.p.unnamed.clear()
        self.p.resolve_blocks(2)
        self.assertEqual(self.roster()[0]["mark"],6.3)
