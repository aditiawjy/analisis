import unittest

from match_patterns import MatchPatterns
from player_tracker import AttackDirection


class PositionDirectionTests(unittest.TestCase):
    teams = ("Merah","Putih")

    def setUp(self):
        self.d = AttackDirection()
        self.now = 0.
        self.way = 1

    def play(self,seconds,red=280,white=340,keeper=None,players=4):
        """Red further left means red attacks to the right (1)."""
        points = [(c,x+20*i,150) for c,x in (("Merah",red),("Putih",white)) for i in range(players)]
        for _ in range(round(seconds*5)):
            self.now += .2
            self.way = self.d.observe(self.now,keeper,points,self.teams,self.way)
        return self.way

    def test_positions_settle_a_wrong_first_guess(self):
        self.way = -1
        self.assertEqual(self.play(8),-1)
        self.assertFalse(self.d.confirmed)
        self.assertEqual(self.play(6),1)
        self.assertTrue(self.d.confirmed and not self.d.conflict)

    def test_goalkeeper_scenes_no_longer_turn_a_settled_direction(self):
        self.play(20)
        points = [("Merah",410,150),("Merah",450,150),("Putih",240,150),("Putih",280,150)]
        for scene in range(2):
            for i in range(8):
                self.now += .2
                self.way = self.d.observe(self.now,(1,560,150),points,self.teams,self.way)
            self.now += 6
        self.assertEqual(self.way,1)
        self.assertFalse(self.d.conflict)

    def test_one_long_attack_does_not_turn_it(self):
        self.play(30)
        self.assertEqual(self.play(12,340,280),1)
        self.assertEqual(self.play(10),1)
        self.assertFalse(self.d.conflict)

    def test_new_half_turns_it_without_a_readable_clock(self):
        self.play(30)
        self.now += 60
        self.assertEqual(self.play(14,340,280),-1)
        self.assertTrue(self.d.confirmed and not self.d.conflict)

    def test_a_long_replay_within_a_half_is_not_half_time(self):
        self.d.clock(55*60,self.now)
        self.play(60)
        self.now += 25
        self.play(.2)
        self.d.clock(57*60,self.now)
        self.assertEqual(self.play(14,340,280),1)
        self.assertTrue(self.d.settled and not self.d.conflict)

    def test_the_whole_half_can_still_correct_a_wrong_start(self):
        self.d.clock(55*60,self.now)
        self.play(22,340,300)
        self.assertEqual(self.way,-1)
        self.assertEqual(self.play(60),1)

    def test_teams_that_keep_changing_places_leave_it_in_doubt(self):
        self.d.clock(55*60,self.now)
        for _ in range(5):
            self.play(5,280,340)
            self.play(5,340,280)
        self.assertTrue(self.d.conflict)

    def test_an_unread_clock_after_a_long_break_holds_nothing(self):
        self.d.clock(40*60,self.now)
        self.play(30)
        self.now += 60
        self.d.clock(40*60,1.)      # still the old reading
        self.assertEqual(self.play(14,340,280),-1)

    def test_the_other_half_starts_afresh(self):
        self.d.clock(40*60,self.now)
        self.play(40)
        self.now += 30
        self.d.clock(47*60,self.now)
        self.assertIsNone(self.d.half)
        self.assertEqual(self.play(14,340,280),-1)
        self.d.clock(53*60,self.now)
        self.assertEqual((self.d.half,self.d.whole),(2,[]))

    def test_level_teams_and_few_players_prove_nothing(self):
        self.play(30,300,305)
        self.play(30,players=2)
        self.assertFalse(self.d.confirmed)

    def test_goalkeeper_guess_against_the_positions_is_doubted(self):
        self.play(5)
        points = [("Merah",410,150),("Merah",450,150),("Putih",240,150),("Putih",280,150)]
        for _ in range(3):
            self.now += .2
            self.way = self.d.observe(self.now,(1,560,150),points,self.teams,self.way)
        self.assertEqual(self.way,-1)
        self.assertTrue(self.d.conflict)

    def test_manual_choice_wins_and_reset_keeps_a_settled_direction(self):
        p = MatchPatterns()
        p.reset(self.teams)
        self.d = p.tracker.orientation
        self.way = -1
        self.assertEqual(self.play(30),-1)
        p.reset()
        p.tracker.orientation.settled = p.tracker.orientation.confirmed = True
        p.reset_stats()
        self.assertTrue(p.tracker.orientation.settled)


if __name__ == "__main__":
    unittest.main()
