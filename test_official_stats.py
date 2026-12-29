import base64
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np

import official_stats as O
from match_patterns import MatchPatterns
from monitor_video import ReportClock, ScoreTracker, TempoTracker

# Parts of real pictures: size of the whole picture, where the part lies, and the part itself.
PES_POJOK = 680,382,34,45,"""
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"""
PES_BOLA = 745,419,37,50,"""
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"""
PES_TEMBAKAN = 744,418,37,50,"""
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"""
EA_TEMBAKAN = 681,383,34,0,"""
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"""
EA_POJOK = 745,419,37,0,"""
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"""
GANTI_PEMAIN = 681,383,34,0,"""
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"""


def picture(sample=None,size=(680,382)):
    """The whole picture as the program gets it; only the part with the panel is real."""
    w,h = sample[:2] if sample else size
    whole = np.full((h,w,3),(60,110,60),np.uint8)
    if sample:
        part = cv2.imdecode(np.frombuffer(base64.b64decode(sample[4]),np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
        whole[sample[3]:sample[3]+part.shape[0],sample[2]:sample[2]+part.shape[1]] = part
    return whole


class Worker:
    """Does the work at once, or when told to."""
    def __init__(self,lazy=False):
        self.lazy,self.jobs = lazy,0

    def submit(self,work,*args):
        self.jobs += 1
        return NS(done=lambda:not self.lazy,result=lambda:work(*args))


def said(first,second,time=10.,minute="20"):
    return O.Said(first,second,time,minute)


class PanelTests(unittest.TestCase):
    def read(self,sample):
        rgb = picture(sample)
        kind = O.visible(rgb)
        if not kind:
            return None,{}
        return kind,O.read_panel(kind,[O.flatten(rgb,O.BOXES[kind.split()[0]])]*3,*O.load_model())[0]

    def test_panels_of_both_games(self):
        self.assertEqual(self.read(PES_POJOK),("PES",{"pojok":(2,1)}))
        self.assertEqual(self.read(PES_BOLA),("PES",{"penguasaan":(54,46)}))
        self.assertEqual(self.read(EA_TEMBAKAN),("EA",{"tembakan":(10,6),"tepat":(7,4)}))
        self.assertEqual(self.read(EA_POJOK),("EA besar",{"pojok":(3,7)}))

    def test_two_numbers_in_one_text(self):
        """SVK-SVN, 64:10: 6 (5) and 9 (4) were read as 15 - 14 on target."""
        self.assertEqual(self.read(PES_TEMBAKAN),("PES",{"tembakan":(6,9),"tepat":(5,4)}))
        # While one side stays unclear, neither statistic is told.
        rgb = picture(PES_TEMBAKAN)
        rgb[76:85,135:165] = rgb[78,170]
        shown = [O.flatten(rgb,O.BOXES["PES"])]*3
        self.assertEqual(O.read_panel("PES",shown,*O.load_model()),({},["tembakan","tepat"]))
        # A title that was never seen before goes to Tesseract.
        model,titles = O.load_model()
        titles = {name:known for name,known in titles.items() if name!="PES_gabungan"}
        shown = [O.flatten(picture(PES_TEMBAKAN),O.BOXES["PES"])]*3
        with patch.object(O.subprocess,"run",return_value=NS(stdout=b"Shots (On target)\n")):
            self.assertEqual(O.read_panel("PES",shown,model,titles,"tesseract"),({"tembakan":(6,9),"tepat":(5,4)},[]))
        self.assertEqual(O.read_panel("PES",shown,model,titles),({},[]))

    def test_the_same_panel_about_two_players_says_nothing(self):
        """URY-POR, 25:28: their faces and names stand where the numbers of the teams would be."""
        rgb = picture(PES_TEMBAKAN)
        for x in (65,163):
            rgb[74:88,x:x+18] = 170,130,110
        self.assertIsNone(O.visible(rgb))

    def test_other_pictures_say_nothing(self):
        self.assertEqual(self.read(GANTI_PEMAIN)[1],{})         # looks like one, but shows two players
        self.assertIsNone(O.visible(picture()))
        for grey in (0,128,255):
            self.assertIsNone(O.visible(np.full((360,640,3),grey,np.uint8)))

    def test_the_size_of_the_video_does_not_matter(self):
        truth = {"tembakan":(10,6),"tepat":(7,4)}
        for width in (640,745,950):
            rgb = cv2.resize(picture(EA_TEMBAKAN),(width,round(width*534/950)),interpolation=cv2.INTER_AREA if width<681 else cv2.INTER_CUBIC)
            with self.subTest(width):
                self.assertEqual(O.visible(rgb),"EA")
                found,unread = O.read_panel("EA",[O.flatten(rgb,O.BOXES["EA"])]*3,*O.load_model())
                # A blown up picture may leave a doubt, but never a wrong number.
                self.assertEqual({**found,**{name:truth[name] for name in unread}},truth)
                self.assertTrue(found)

    def test_a_pair_is_only_taken_when_no_other_fits_as_well(self):
        self.assertEqual(O.choose([(10,-.1),(16,-1.)],[(6,-.1)],"tembakan"),(10,6))
        self.assertIsNone(O.choose([(10,-.1),(16,-.2)],[(6,-.1)],"tembakan"))
        self.assertIsNone(O.choose([(10,-3.)],[(6,-.1)],"tembakan"))
        self.assertIsNone(O.choose([],[(6,-.1)],"tembakan"))
        # MEX-ARG, 53:31: a blurred 4 was told as 8 shots.
        self.assertIsNone(O.choose([(1,-.1)],[(8,-.36),(4,-.62)],"tembakan"))
        self.assertIsNone(O.choose([(1,-.1)],[(8,-.36),(4,-.9)],"tembakan"))
        # A 1 that fits badly, but far better than any other number.
        self.assertEqual(O.choose([(1,-.33),(11,-4.6)],[(2,0.),(7,-2.1)],"pojok"),(1,2))
        self.assertEqual(O.choose([(84,-.2),(34,-.5)],[(91,-.1)],"akurasi"),(84,91))
        # Both shares of the ball make a hundred, which settles a doubtful digit.
        self.assertEqual(O.choose([(64,-.1),(54,-.2)],[(46,-.1),(48,-.3)],"penguasaan"),(54,46))
        self.assertIsNone(O.choose([(64,-.1)],[(46,-.1)],"penguasaan"))


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.o = O.OfficialStats()

    def show(self,sample,start,seconds,minute=""):
        for i in range(round(seconds*8)):
            self.o.observe(picture(sample),start+i/8,minute)

    def test_a_panel_is_read_once_it_is_gone(self):
        worker = Worker()
        self.show(PES_POJOK,10,2,"~61:20")
        self.assertEqual(self.o.poll(worker),[])
        self.show(None,12,1)
        self.assertEqual((self.o.poll(worker),worker.jobs),([],1))
        self.assertEqual(self.o.poll(worker),["pojok"])
        self.assertEqual(self.o.said["pojok"],O.Said(2,1,10.,"61",True))
        self.assertEqual(self.o.text(("AUS","QAT")),"Angka resmi gim (AUS - QAT):  sepak pojok 2 - 1 (menit 61)")
        # The same panel once more is no news, and another match knows nothing of it.
        self.show(PES_POJOK,20,2,"63:00")
        self.show(None,22,1)
        self.assertEqual((self.o.poll(worker),self.o.poll(worker)),([],[]))
        self.assertEqual(self.o.said["pojok"].minute,"63")
        self.o.forget()
        self.assertEqual((self.o.said,self.o.text()),({},""))

    def test_two_panels_in_a_row_and_a_very_long_one(self):
        self.show(PES_POJOK,10,1)
        self.show(PES_BOLA,11,1)            # the same box, so one job; its pictures are parted later
        self.show(EA_TEMBAKAN,12,6)
        self.show(None,18,1)
        self.assertEqual([kind for kind,*_ in self.o.queue],["PES","EA","EA"])
        for _ in range(4):
            self.o.poll(Worker())
        self.assertEqual({name:value[:2] for name,value in self.o.said.items()},
                         {"pojok":(2,1),"penguasaan":(54,46),"tembakan":(10,6),"tepat":(7,4)})

    def test_an_answer_for_the_match_before_is_dropped(self):
        worker = Worker(lazy=True)
        self.show(PES_POJOK,10,1)
        self.show(None,11,1)
        self.o.poll(worker)
        self.o.forget()
        worker.lazy = False
        self.assertEqual((self.o.poll(worker),self.o.said),([],{}))

    def test_a_flash_of_two_pictures_is_not_read(self):
        self.show(PES_POJOK,10,.25)
        self.show(None,11,1)
        self.assertEqual(self.o.queue,[])

    def test_a_failure_does_not_stop_the_program(self):
        with patch.object(O,"read_panel",side_effect=ValueError("rusak")),patch("builtins.print"):
            self.show(PES_POJOK,10,1)
            self.show(None,11,1)
            self.o.poll(Worker())
            self.assertEqual(self.o.poll(Worker()),[])
        self.assertIsNone(self.o.job)

    def test_without_the_model_nothing_is_collected(self):
        with patch.object(O,"load_model",return_value=(None,None)):
            o = O.OfficialStats()
        o.observe(picture(PES_POJOK),10)
        self.assertEqual(o.pictures,[])

    def test_a_count_never_falls_unless_seen_twice(self):
        self.assertTrue(self.o.accept("tembakan",said(8,3)))
        self.assertFalse(self.o.accept("tembakan",said(3,4,20.)))
        self.assertEqual(self.o.said["tembakan"][:2],(8,3))
        self.assertTrue(self.o.accept("tembakan",said(3,5,30.)))        # the 8 was the misreading
        self.assertEqual(self.o.said["tembakan"][:2],(3,5))
        # Shares do go down.
        self.o.accept("penguasaan",said(60,40))
        self.assertTrue(self.o.accept("penguasaan",said(55,45,20.)))

    def test_an_earlier_minute_belongs_to_another_match(self):
        self.o.accept("pojok",said(5,2,10.,"82"))
        self.o.accept("tembakan",said(0,1,400.,"12"))
        self.assertEqual(list(self.o.said),["tembakan"])
        self.o.accept("pojok",said(1,0,500.,""))                        # the clock was not read
        self.assertEqual(list(self.o.said),["tembakan","pojok"])

    def test_events_after_the_panel_are_added(self):
        self.o.accept("tembakan",said(10,6))
        shots = [(5.,"a",12.),(10.5,"b",12.),(20.,"a",12.),(21.,"b",9.),(22.,"b",9.)]
        self.assertEqual(self.o.counted("tembakan",1,shots,1.),dict(a=11,b=8))
        self.assertEqual(self.o.counted("tembakan",-1,shots,1.),dict(a=7,b=12))
        self.assertIsNone(self.o.counted("tembakan",None,shots))
        self.assertIsNone(self.o.counted("pojok",1,shots))

    def test_the_corner_that_is_waited_for_is_not_in_the_number_of_pes_yet(self):
        """GER-URY, 68:09: Uruguay takes its second one while the panel says 2 - 1."""
        for sample,second in ((PES_POJOK,2),(EA_POJOK,None)):
            o = O.OfficialStats()
            for i in range(12):
                o.observe(picture(sample),10+i/8,"68")
            o.observe(picture(),13.)
            worker = Worker()
            o.poll(worker)
            self.assertEqual(o.poll(worker),["pojok"])
            if second is None:      # not known for EA FC, so there it is taken for one of them
                self.assertEqual(o.counted("pojok",1,[(12.,"b")],8.),dict(zip("ab",o.said["pojok"][:2])))
                continue
            self.assertEqual(o.said["pojok"],O.Said(2,1,10.,"68",True))
            for noticed,number in ((-20.,1),(8.,2),(14.,2)):
                self.assertEqual(o.counted("pojok",1,[(noticed,"b")],8.),dict(a=2,b=number))
            again = O.OfficialStats()
            again.load(json.loads(json.dumps(o.dump())),lambda t:t+100)
            self.assertEqual(again.said["pojok"],O.Said(2,1,110.,"68",True))

    def test_saved_numbers_return_but_not_over_newer_ones(self):
        self.o.accept("pojok",said(2,1,100.,"61"))
        self.o.accept("tembakan",said(4,1,100.,"61"))
        saved = self.o.dump()
        o = O.OfficialStats()
        o.accept("pojok",said(3,1,5.,"70"))
        o.load(saved,lambda t:t-120)
        self.assertEqual(o.said,{"pojok":said(3,1,5.,"70"),"tembakan":said(4,1,-20.,"61")})


class LastMinutesTests(unittest.TestCase):
    """NED - MAR, 88th minute: the game showed 5 - 0 shots for the last minutes, not for the match."""
    def panel(self):
        o = O.OfficialStats()
        o.said = {"penguasaan":O.Said(61,38,100.,"88"),"tembakan":O.Said(5,0,100.,"88"),"operan":O.Said(88,111,50.,"77")}
        return o

    def test_a_panel_that_misses_shots_is_dropped_with_its_possession(self):
        o = self.panel()
        self.assertEqual(o.refute([(10.,1),(20.,1),(30.,0)]),["penguasaan","tembakan"])
        self.assertEqual(list(o.said),["operan"])
        self.assertEqual(o.refute([(10.,1),(20.,1)]),[])

    def test_one_shot_too_many_or_later_ones_prove_nothing(self):
        o = self.panel()
        self.assertEqual(o.refute([(10.,1),(101.,1),(102.,1)]+[(t,0) for t in range(6)]),[])
        self.assertEqual(len(o.said),3)

    def test_sides_follow_the_scoreboard(self):
        for order,left in ((1,3),(-1,1),(None,3)):
            board = NS(official=self.panel(),team_order=lambda p:order)
            shots = NS(shots=NS(done=[(10.,"a",9.),(20.,"a",9.),(30.,"a",9.)]))      # team a shot three times
            ScoreTracker.check_official(board,shots)
            self.assertEqual(len(board.official.said),left)


class ProgramTests(unittest.TestCase):
    def test_only_another_match_ends_them(self):
        b = ScoreTracker()
        b.names,b.score,b.names_seen = ("GER","ESP"),(2,0),100
        b.official.accept("pojok",said(2,1))
        b.release()
        self.assertEqual(len(b.official.said),1)
        b.observe_board(dict(nama_1="GER",nama_2="ESP",menit=None),110)
        self.assertEqual(len(b.official.said),1)
        b.release()
        self.assertTrue(b.observe_board(dict(nama_1="USA",nama_2="CAN",menit=None),130))
        self.assertEqual(b.official.said,{})

    def test_a_panel_during_a_change_of_match_belongs_to_the_new_one(self):
        """HUN-POL to NAP-ASM: the panel was read before the board showed the new names."""
        def board():
            b = ScoreTracker()
            b.names,b.score,b.names_seen = ("HUN","POL"),(0,0),100
            b.official.accept("penguasaan",said(60,40,50.,"55"))
            b.official.accept("pojok",said(4,5,50.,"55"))
            return b
        new = dict(nama_1="USA",nama_2="CAN",menit=None)
        for released in (True,False):
            b = board()
            if released:
                b.release()
            b.official.accept("akurasi",said(80,81,103.,"59"))      # just after the last look at the names
            b.official.accept("tepat",said(3,1,112.,""))
            b.official.accept("pojok",said(1,0,113.,""))            # fewer than before, so in doubt
            self.assertEqual(sorted(b.official_said()),["akurasi","penguasaan","pojok"])
            self.assertEqual(b.official_said()["pojok"][:2],(4,5))
            b.official.began,b.official.kind,b.official.pictures = 114.,"PES",[0]
            b.official.queue = [("PES",[0],90.,""),("PES",[0],115.,"")]
            b.official.job = NS(done=lambda:False),111.,""
            found = [b.observe_board(new,t) for t in (116,118,120,122)]
            self.assertEqual(sum(found),1)
            self.assertEqual({name:s[:2] for name,s in b.official.said.items()},{"tepat":(3,1),"pojok":(1,0)})
            self.assertEqual((len(b.official.pictures),[p[2] for p in b.official.queue],b.official.job[1]),(1,[115.],111.))
            self.assertEqual(b.official_said(),b.official.said)     # the new names are seen now
        # The same match comes back after the release: nothing is lost, and nothing is hidden for long.
        b = board()
        b.release()
        b.official.accept("tepat",said(3,1,112.,""))
        b.observe_board(dict(nama_1="HUN",nama_2="POL",menit=None),116)
        self.assertEqual(sorted(b.official_said()),["penguasaan","pojok","tepat"])
        # What was still being read when the match changed is dropped as well.
        b.official.job,b.official.began = (NS(done=lambda:False),90.,""),90.
        b.official.leave(100)
        self.assertEqual((b.official.job,b.official.pictures,sorted(b.official.said)),(None,[],["tepat"]))

    def test_the_log_always_has_the_same_columns(self):
        rows = []
        b = ScoreTracker()
        logger = NS(match_number=1,write_15=rows.append,write_60=lambda row:None,write_summary=lambda:None)
        clock = ReportClock(MatchPatterns(),TempoTracker(),logger,0,b)
        with patch("builtins.print"):
            clock.tick(15)
            b.official.accept("penguasaan",said(54,46,12.,"82"))
            clock.tick(30)
        self.assertEqual(list(rows[0]),list(rows[1]))
        self.assertEqual([rows[0][f"resmi_penguasaan_{k}"] for k in (1,2,"menit")],["","",""])
        self.assertEqual([rows[1][f"resmi_penguasaan_{k}"] for k in (1,2,"menit")],[54,46,"82"])


if __name__ == "__main__":
    unittest.main()
