import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS

import numpy as np

from ball_tracker import BallTracker
from chance_tracker import chance_text
from match_patterns import MatchPatterns
from pitch_mapper import PitchMapper
from player_tracker import HOPELESS


def detector(error=None):
    return NS(pitch=PitchMapper(),detect=Mock(side_effect=error,return_value=[]),
              reset=Mock(),generation=1,ball=BallTracker(),keeper=None,ids={},sizes={},
              other_kits={},tile_count=0,shift=None)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name)/"test.log"
        self.logger = logging.Logger("test.yolo")
        def close():
            for handler in self.logger.handlers:
                handler.close()
        self.addCleanup(close)
        for item in (patch("player_tracker.YOLO_LOG",self.log),
                     patch("player_tracker.logging.getLogger",return_value=self.logger),
                     patch("vision_yolo.session")):
            item.start()
            self.addCleanup(item.stop)
        self.p = MatchPatterns()
        self.p.reset(("Merah","Putih"))
        self.t = self.p.tracker
        self.t.recovery.profile = "16"
        self.frame = np.zeros((360,640,3),np.uint8)

    def test_retry_without_match_reset(self):
        p,t = self.p,self.t
        t.direction = -1
        p.entries.events.append((8,"a"))
        p.shots.done.append((8,"b",11))
        p.defense.passes.append((8,0))
        p.defense.seen[0] = 8
        p.chances.history.append((9.9,3.,1.))
        t.body = detector(RuntimeError("lost device"))
        good = detector()
        with patch("vision_yolo.BodyTracker",side_effect=[OSError("driver"),good]) as factory:
            p.observe(self.frame,10)
            self.assertTrue(t.offline)
            self.assertEqual(p.chances.stats(10)["peluang_a"],"")
            self.assertIn("dijeda",chance_text(p,t.teams,10)[0])
            p.observe(self.frame,11)
            factory.assert_not_called()
            p.observe(self.frame,12)
            self.assertEqual(t.recovery.retry_at,16)
            p.observe(self.frame,15)
            self.assertEqual(factory.call_count,1)
            p.observe(self.frame,16)
            self.assertFalse(t.offline)
            self.assertIs(t.body,good)
            self.assertEqual(t.recovery.failures,0)
            self.assertEqual(t.recovery.recovered,1)
            self.assertTrue(good.pitch.wide)
            self.assertEqual(t.teams,("Merah","Putih"))
            self.assertEqual(t.direction,-1)
            self.assertEqual(p.entries.events,[(8,"a")])
            self.assertEqual(p.shots.done,[(8,"b",11)])
            self.assertEqual(p.defense.counts(16,0,"pass"),(1,1))
            self.assertEqual(p.chances.shown(9.9),(3.,1.))
        log = self.log.read_text(encoding="utf8")
        for value in ("Traceback","lost device","driver","YOLO pulih"):
            self.assertIn(value,log)

    def test_startup_failure_and_failed_first_frame(self):
        with patch("vision_yolo.BodyTracker",side_effect=[ValueError("load"),detector(RuntimeError("run")),detector()]):
            self.t.start_body(0)
            self.assertTrue(self.t.offline)
            self.p.observe(self.frame,2)
            self.assertTrue(self.t.offline)
            self.assertEqual(self.t.recovery.retry_at,6)
            self.p.observe(self.frame,6,pause="Jeda")
            self.assertTrue(self.t.offline)
            self.p.observe(self.frame,7)
            self.assertFalse(self.t.offline)

    def test_no_teams_are_chosen_while_the_detector_is_away(self):
        spots = [(name,100.+40*i,120.+30*j) for j,name in enumerate(("Gelap","Hijau")) for i in range(5)]
        for failures,chosen in ((2,()),(HOPELESS,("Gelap","Hijau"))):
            t = MatchPatterns().tracker
            t.recovery.enabled,t.recovery.failures,t.recovery.retry_at = True,failures,1000.
            with patch("player_tracker.shirts",return_value=spots),patch("builtins.print"):
                for i in range(80):
                    t.observe(self.frame,10+i*.25)
            self.assertEqual(t.teams,chosen)

    def test_bounded_backoff(self):
        with patch("vision_yolo.BodyTracker",side_effect=RuntimeError("still offline")):
            self.t.start_body(0)
            self.assertEqual(self.t.recovery.retry_at,2)
            for delay in (4,8,16,30,30):
                t = self.t.recovery.retry_at
                self.p.observe(self.frame,t)
                self.assertEqual(self.t.recovery.retry_at,t+delay)

    def test_reset_error(self):
        self.t.body = detector()
        self.t.body.reset.side_effect = RuntimeError("reset failed")
        self.p.observe(self.frame,5,pause="Jeda")
        self.assertTrue(self.t.offline)
        self.assertEqual(self.t.recovery.retry_at,7)
