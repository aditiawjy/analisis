import unittest
from types import SimpleNamespace as NS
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

    def test_a_two_coloured_shirt_does_not_become_both_teams(self):
        # AS Monaco: red and white halves look like two teams in the close-ups.
        near,wide = {"Merah":6,"Putih":3,"Gelap":3},{"Putih":8,"Merah":1,"Gelap":4}
        self.play(*[near]*28,*[wide]*200,seconds=57)
        self.assertEqual(self.tracker.teams,("Gelap","Putih"))

    def test_a_dark_red_shirt_does_not_wait_for_ever(self):
        # Qatar: one dark red team, read as red or dark in turn.
        self.assertLessEqual(self.play({"Putih":5,"Merah":4,"Gelap":1},{"Putih":5,"Merah":1,"Gelap":4},
                                       {"Putih":5,"Merah":3,"Gelap":2},{"Putih":5,"Merah":2,"Gelap":3}),16)
        self.assertIn("Putih",self.tracker.teams)

    STRIPED = {"Merah":5,"Putih":4,"Biru":3},{"Merah":4,"Putih":5,"Biru":3},{"Merah":5,"Putih":6,"Biru":1}

    def vote(self,pale,*frames,count=30):
        """Votes gathered over some pictures, then the check for a striped shirt."""
        tracker = PlayerTracker()
        tracker.pale = pale
        eligible = {}
        for i in range(count):
            frame = frames[i%len(frames)]
            tracker.polls += 1
            for name,n in frame.items():
                eligible[name] = eligible.get(name,0)+n
                tracker.group_frames[name] += n>=3
        frames = tracker.group_frames.copy()
        joined = tracker.join_stripes(eligible,dict(frames),frames)
        return joined,set(eligible)

    def test_blue_and_white_stripes_are_one_team(self):
        # Real Sociedad against Torino: a white front with blue in it, a blue back.
        self.assertEqual(self.vote([150,100],*self.STRIPED),(True,{"Merah","Biru"}))

    def test_plain_white_shirts_are_not_joined_with_blue(self):
        self.assertEqual(self.vote([150,40],*self.STRIPED),(False,{"Merah","Putih","Biru"}))

    def test_blue_against_white_without_a_third_team_stays_two_teams(self):
        self.assertEqual(self.vote([150,120],{"Biru":5,"Putih":5,"Merah":1}),(False,{"Merah","Putih","Biru"}))

    def test_a_few_blue_shirts_are_not_joined(self):
        self.assertFalse(self.vote([150,120],{"Merah":5,"Putih":6,"Biru":1})[0])

    def stripes(self,teams,backs,pale,pictures=60):
        """Whether blue backs join the white team after the lock."""
        tracker = PlayerTracker()
        tracker.teams = teams
        tracker.body = NS(striped=False,other_kits={"Biru":0},pale=pale)
        with mock.patch("builtins.print"):
            for i in range(pictures):
                tracker.body.other_kits = {"Biru":backs[i%len(backs)]}
                tracker.notice_stripes()
        return tracker.body.striped

    def test_blue_backs_join_the_white_team_after_the_lock(self):
        self.assertTrue(self.stripes(("Merah","Putih"),(2,0,3),(5,3)))
        self.assertFalse(self.stripes(("Merah","Putih"),(2,0,3),(5,3),pictures=30))

    def test_a_blue_referee_or_a_dark_opponent_changes_nothing(self):
        self.assertFalse(self.stripes(("Merah","Putih"),(1,1,0),(5,3)))
        self.assertFalse(self.stripes(("Merah","Putih"),(2,0,3),(5,1)))
        self.assertFalse(self.stripes(("Gelap","Putih"),(2,0,3),(5,3)))
        self.assertFalse(self.stripes(("Biru","Merah"),(2,0,3),(5,3)))

    def test_officials_do_not_become_a_team(self):
        self.assertIsNone(self.play({"Merah":8,"Gelap":2},{"Merah":8,"Gelap":1}))


class ShirtTests(unittest.TestCase):
    def colours(self,*shirts,teams=(),striped=False):
        """Colour read for one player per shirt, by default before the teams are known."""
        import vision_yolo
        image = np.full((360,640,3),(60,135,32),np.uint8)
        rows = []
        for i,colour in enumerate(shirts):
            x,y,w,h = 120+110*i,180,18,40
            image[y-15:y+3,x-6:x+7] = colour
            rows.append((x,y,w,h,.8))
        body = self.body = vision_yolo.BodyTracker()
        body.striped = striped
        with mock.patch.object(vision_yolo,"people",return_value=rows):
            points = body.detect(image,0,teams,player_tracker.shirt_masks(image))
        return {round((x-120)/110):colour for colour,x,_ in points}

    def test_slate_grey_counts_as_dark(self):
        # Marseille's away shirt: too bright for black, too grey for blue.
        self.assertEqual(self.colours((83,86,104),(83,86,104),(235,235,235)),{0:"Gelap",1:"Gelap",2:"Putih"})

    def test_faded_maroon_counts_as_red(self):
        # Torino and Milan: small players fade to brown, above bright white shorts.
        brown = np.full((18,13,3),(107,91,77),np.uint8)
        brown[13:] = 225
        self.assertEqual(self.colours(brown,(235,235,235),(83,86,104)),{0:"Merah",1:"Putih",2:"Gelap"})
        self.assertEqual(self.colours(brown,(235,235,235),teams=("Merah","Putih")),{0:"Merah",1:"Putih"})
        # No red team in this match: leave it alone.
        self.assertNotIn(0,self.colours((107,91,77),(235,235,235),teams=("Biru","Putih")))

    def test_navy_with_a_red_stripe_is_not_maroon(self):
        """Paris, small and blurred: the stripe turns the shirt purple, the shorts stay navy."""
        from vision_yolo import dark_red_votes
        shirt = np.full((20,10,3),(107,98,89),np.uint8)
        self.assertEqual(dark_red_votes(shirt),0)
        shirt[:] = 104,90,62
        self.assertGreater(dark_red_votes(shirt),0)
        shirt[14:] = 30,34,62
        self.assertEqual(dark_red_votes(shirt),0)
        self.assertGreater(dark_red_votes(shirt,.35),0)     # the opponent is known not to be dark

    def test_blue_back_of_a_striped_shirt(self):
        shirts = (30,60,190),(235,235,235),(190,30,40)
        self.assertEqual(self.colours(*shirts,teams=("Merah","Putih"),striped=True),{0:"Putih",1:"Putih",2:"Merah"})
        self.assertEqual(self.colours(*shirts,teams=("Merah","Putih")),{1:"Putih",2:"Merah"})
        self.assertEqual(self.body.pale,[1,0])

    def test_other_shirts_keep_their_colour(self):
        self.assertEqual(self.colours((30,60,190),(190,30,40),(235,235,235)),{0:"Biru",1:"Merah",2:"Putih"})


if __name__ == "__main__":
    unittest.main()
