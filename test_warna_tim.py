import unittest
from unittest import mock

import numpy as np

import player_tracker
from player_tracker import PlayerTracker


class LockTests(unittest.TestCase):
    """Which shirt colours become the two teams, and how soon."""
    def play(self,*frames,step=.25,seconds=30):
        """Repeat frames of {colour: players}; returns the lock time or None."""
        tracker = self.tracker = PlayerTracker()
        tracker.lines_seen = 0
        image = np.zeros((360,640,3),np.uint8)
        with mock.patch("builtins.print"),mock.patch.object(PlayerTracker,"on_field",lambda t,now:now>=6):
            for i in range(int(seconds/step)):
                points = [(c,40+30*k,100+40*j) for j,(c,n) in enumerate(frames[i%len(frames)].items())
                          for k in range(n)]
                with mock.patch.object(player_tracker,"shirts",return_value=points):
                    tracker.observe(image,i*step)
                if tracker.teams:
                    return i*step
        return None

    def test_navy_shirts_in_changing_light_are_one_team(self):
        when = self.play({"Gelap":3,"Putih":5},{"Gelap":2,"Biru":2,"Putih":5},{"Gelap":1,"Biru":3,"Putih":6})
        self.assertEqual(self.tracker.teams,("Gelap","Putih"))
        self.assertLessEqual(when,7)

    def test_a_blue_team_stays_blue(self):
        self.play({"Biru":5,"Putih":5},{"Biru":4,"Gelap":1,"Putih":5},{"Biru":3,"Gelap":3,"Putih":5})
        self.assertEqual(self.tracker.teams,("Biru","Putih"))

    def test_blue_against_dark_stays_two_teams(self):
        self.play({"Biru":5,"Gelap":5},{"Biru":5,"Gelap":5,"Putih":1})
        self.assertEqual(self.tracker.teams,("Biru","Gelap"))

    def test_few_dark_players_still_lock_quickly_when_clear(self):
        self.assertLessEqual(self.play({"Gelap":3,"Putih":4}),7)

    def test_a_frequent_third_colour_delays_the_lock(self):
        two,three = {"Gelap":3,"Putih":5},{"Gelap":3,"Putih":5,"Kuning":3}
        self.assertLessEqual(self.play(two),7)
        # A third group in 4 of 11 frames: wait for the votes instead.
        when = self.play(two,three,two,two,three,two,two,three,two,two,three)
        self.assertGreater(when,7)
        self.assertEqual(self.tracker.teams,("Gelap","Putih"))

    def test_officials_do_not_become_a_team(self):
        self.assertIsNone(self.play({"Merah":8,"Gelap":2},{"Merah":8,"Gelap":1}))


if __name__ == "__main__":
    unittest.main()
