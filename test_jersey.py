import unittest

import numpy as np

from radar import GoalApproach, TeamEvents, jersey_groups


class JerseyTests(unittest.TestCase):
    def test_duration_survives_jersey_changes_and_cuts(self):
        events = TeamEvents("NZL vs WAL")
        groups = {"putih": [(100, 90)], "merah": [(300, 90)]}
        events.confirm(("putih", "merah", True))
        events.observe(0, groups, (100,99), None, events.profile, 1)
        events.observe(.4, groups, (100,99), None, events.profile, 1)
        events.observe(.6, groups, None, None, events.profile, 1)
        events.reset_track()
        events.confirm(("putih", "merah", False))
        for t in (10, 10.8):
            events.observe(t, groups, None, None, events.profile, 2, foot_hint=(300,99))
        self.assertAlmostEqual(events.duration["home"], .4)
        self.assertAlmostEqual(events.duration["away"], .8)
        self.assertAlmostEqual(events.duration["unknown"], .2)
        self.assertEqual(events.samples, {"home":2, "away":2, "unknown":1})
        self.assertFalse(events.observed)

    def test_contested_hint_is_unknown(self):
        events = TeamEvents("NZL vs WAL", ("putih","merah",True))
        groups = {"putih": [(100,90)], "merah": [(105,90)]}
        events.observe(0, groups, None, None, events.profile, 1, foot_hint=(102,99))
        self.assertIsNone(events.side)

    def test_black_kit(self):
        frame = np.full((360,640,3), (37,67,35), np.uint8)
        frame[90:105,90:110] = (32,34,40)
        groups = jersey_groups(frame, [(100,100),(200,100)])
        self.assertEqual(groups["hitam"], [(100,100)])

    def test_total_without_team_and_duplicate(self):
        shots = GoalApproach()
        self.assertFalse(shots.measured)
        shots.count(1, False, (500,180))
        shots.count(1.25, True, None)
        self.assertEqual(shots.total, 1)
        shots.count(4, True, None)
        self.assertEqual(shots.total, 2)

    def test_confirmation_and_switch(self):
        groups = {"biru": [(100, 90), (180, 92)], "merah": [(300, 90), (350, 97)]}
        teams = "BIH vs AUT"
        events = TeamEvents()
        for i in range(6):
            events.observe(i, groups, (100, 99), None, teams, None)
        self.assertEqual(set(events.suggestion().split(" / ")), set(groups))
        self.assertFalse(events.visible)
        for colors, side in [(("biru", "merah"), "home"), (("merah", "biru"), "away")]:
            events = TeamEvents(teams, (*colors, True))
            events.observe(7, groups, (100, 99), None, teams, None)
            self.assertEqual(events.side, side)
            self.assertFalse(events.observed)
            self.assertEqual(events.samples[side], 1)
        events.observe(8, groups, None, None, "AAA vs BBB", 2)
        self.assertIsNone(events.kit)
        self.assertFalse(events.visible)
        self.assertEqual(sum(events.samples.values()), 0)
