import unittest
from unittest.mock import Mock

from match_patterns import MatchPatterns
from monitor_video import ReportClock, ScoreTracker, TempoTracker, clock_jumped


def row(a,b,clock=None,score=None):
    values = dict(nama_1=a,nama_2=b,menit=clock)
    if score:
        values.update(skor_1=score[0],skor_2=score[1])
    return values


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.b = ScoreTracker()
        self.b.names,self.b.score,self.b.names_seen = ("GER","ESP"),(2,0),100
        self.b.observe_clock("69:30",98)
        self.b.observe_clock("69:37",100)

    def test_clock(self):
        self.assertTrue(clock_jumped(69*60,67*60,20))
        self.assertTrue(clock_jumped(1500,2800,20))
        for old,new,elapsed in ((47*60,45*60,30),(94*60,90*60,30),(4000,4100,20),(4000,3970,5),(None,5,1)):
            self.assertFalse(clock_jumped(old,new,elapsed))

    def test_other_teams_after_a_break_need_two_readings_and_no_score(self):
        self.b.expire_clock(110,True)
        self.assertFalse(self.b.observe_board(row("USA","CAN","67:20"),120))
        self.assertTrue(self.b.observe_board(row("USA","CAN","67:30"),122))
        self.assertEqual((self.b.names,self.b.score,self.b.clock,self.b.left_at),(("USA","CAN"),None,"67:30",100))
        self.assertFalse(self.b.observe_board(row("USA","CAN","67:40",(1,1)),124))

    def test_other_teams_without_a_break_or_clock(self):
        self.assertEqual([self.b.observe_board(row("USA","CAN",None,(0,1)),t) for t in (120,122,124)],[False,False,True])
        self.assertEqual(self.b.score,(0,1))

    def test_one_misread_or_swapped_name_is_the_same_match(self):
        self.b.expire_clock(101,True)
        for i in range(6):
            self.assertFalse(self.b.observe_board(row("GER","EST",f"70:{i*8:02d}",(2,0)),102+i*2))
            self.assertFalse(self.b.observe_board(row("ESP","GER",None,(0,2)),103+i*2))
        self.assertEqual(self.b.names,("GER","ESP"))

    def test_one_shared_team_needs_the_clock(self):
        self.assertFalse(self.b.observe_board(row("GER","ITA","12:00"),120))
        self.assertTrue(self.b.observe_board(row("GER","ITA","12:10"),122))

    def test_unlisted_clubs_need_the_clock(self):
        clubs = "XYA","XYB"         # made up, so that they never come into the list
        for t in (120,122,124,126):
            self.assertFalse(self.b.observe_board(row(*clubs,None,(0,1)),t))
        self.assertFalse(self.b.observe_board(row(*clubs,"12:00"),128))
        self.assertTrue(self.b.observe_board(row(*clubs,"12:10"),130))
        self.assertEqual(self.b.names,clubs)

    def test_misread_club_is_corrected_without_a_new_match(self):
        self.b.names = "PSS","VAL"
        self.assertFalse(self.b.observe_board(row("PSG","VAL","69:50",(2,0)),103))
        self.assertEqual((self.b.names,self.b.score),(("PSG","VAL"),(2,0)))
        self.assertFalse(self.b.observe_board(row("PSS","VAL","69:58",(2,0)),105))
        self.assertEqual(self.b.names,("PSG","VAL"))

    def test_broken_name_is_corrected_and_the_match_stays_seen(self):
        """GE RR - POL was never corrected, so ESP - RUS got its four shots and its best player."""
        self.b.names = "GE RR","ESP"
        self.assertFalse(self.b.observe_board(row("GER","ESP","69:50",(2,0)),103))
        self.assertEqual((self.b.names,self.b.score,self.b.names_seen),(("GER","ESP"),(2,0),103))
        self.b.observe_board(row("GER","ESP","69:58",(2,0)),105)
        self.assertEqual(self.b.names_seen,105)
        # A real code is never replaced, nor a broken one when the clock is of another match or unread.
        self.assertFalse(self.b.observe_board(row("ITA","ESP","70:06",(2,0)),107))
        self.b.names = "GE RR","ESP"
        for name,clock in (("GER","12:00"),("GER",None),("RUS","70:12")):
            self.assertFalse(self.b.observe_board(row(name,"ESP",clock),109))
            self.assertEqual(self.b.names,("GE RR","ESP"))

    def test_a_name_misread_all_along_still_proves_the_match(self):
        for t,clock in ((110,"70:30"),(120,"71:30"),(130,"72:30")):
            self.assertFalse(self.b.observe_board(row("GER","EST",clock,(2,0)),t))
            self.assertEqual((self.b.names,self.b.names_seen),(("GER","ESP"),t))
        self.b.observe_board(row("GER","ITA","12:00"),132)
        self.b.observe_board(row("USA","CAN","73:00"),134)
        # A known name may be the next match of the same team.
        self.b.observe_board(row("GER","BRA","73:20"),136)
        self.assertEqual(self.b.names_seen,130)

    def test_counts_of_a_broken_name_do_not_reach_the_next_match(self):
        """The whole way: Kenali ulang, a broken first name, the right one, and then another match."""
        b = ScoreTracker()
        for t,clock in ((101,"53:20"),(103,"53:32")):
            b.observe_board(row("GE RR","POL",clock,(0,0)),t)
        p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.locked_at,p.began = 104,103
        p.shots.done.append((130,"a",9.))
        for t in range(105,300,4):
            total = 3212+(t-103)*5
            self.assertFalse(b.observe_board(row("GER","POL",f"{total//60:02d}:{total%60:02d}",(0,0)),t))
        found = [b.observe_board(row("ESP","RUS",None,(3,0)),t) for t in (320,322,325)]
        self.assertEqual((found[-1],b.left_at),(True,297))
        ReportClock(p,TempoTracker(),Mock(),0,b).next_match(TempoTracker(),325)
        self.assertEqual((p.shots.done,p.resumed),([],None))

    def test_release_then_other_match_is_a_new_one(self):
        self.b.release()
        self.b.release()
        self.assertEqual(self.b.names,("",""))
        self.assertTrue(self.b.observe_board(row("USA","CAN","67:20",(0,1)),125))
        self.assertEqual((self.b.names,self.b.score,self.b.left_at),(("USA","CAN"),(0,1),100))

    def test_release_then_same_match_goes_on(self):
        self.b.release()
        self.assertFalse(self.b.observe_board(row("GER","ESP","71:00"),125))
        self.assertEqual((self.b.names,self.b.score),(("GER","ESP"),(2,0)))

    def test_first_board_ever_is_not_a_switch(self):
        b = ScoreTracker()
        b.release()
        self.assertFalse(b.observe_board(row("USA","CAN","67:20"),5))

    def test_teams_locked_in_the_new_match_are_kept(self):
        for locked,left,kept in ((120,100,True),(90,100,False),(None,100,False),(120,None,False)):
            p = MatchPatterns()
            p.reset(("Merah","Putih"))
            p.tracker.locked_at = locked
            self.b.left_at = left
            clock = ReportClock(p,TempoTracker(),Mock(),0,self.b)
            clock.next_match(TempoTracker(),130)
            self.assertEqual(bool(p.tracker.teams),kept)
            self.assertEqual(p.tracker.locked_at,locked if kept else None)

    def test_counts_stay_when_only_the_names_came_late(self):
        """Kenali ulang, a new match, and its board readable a minute later."""
        for began,kept in ((104,True),(95,False)):
            p = MatchPatterns()
            p.reset(("Gelap","Putih"))
            p.tracker.locked_at,p.began = 110,began
            p.shots.done.append((112,"a",9.))
            self.b.left_at = 100
            clock = ReportClock(p,TempoTracker(),Mock(),0,self.b)
            clock.next_match(TempoTracker(),130)
            self.assertEqual(len(p.shots.done),kept)
            self.assertEqual(bool(p.resumed),kept)
            self.assertEqual(p.tracker.teams,("Gelap","Putih"))
            clock.logger.next_match.assert_called_once()
            # The next switch is a real one.
            p.tracker.locked_at,self.b.left_at = 110,200
            clock.next_match(TempoTracker(),230)
            self.assertEqual(p.shots.done,[])


if __name__ == "__main__":
    unittest.main()
