import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cek_peluang import by_shot, by_signal, shot_report, signal_report
from monitor_video import AnalysisLogger
from goal_pattern import GoalStory
from signal_log import NO, PASS_FIELDS, SHOT_FIELDS, UNKNOWN, YES, PassWatch, ShotWatch, SignalWatch
from weak_spots import BEHIND, OUTRUN, WeakSpots


class Board:
    def __init__(self):
        self.score,self.order = (0,0),1

    def display_names(self):
        return "ARG","ESP"

    def team_order(self,patterns):
        return self.order

    def shown_clock(self):
        return "12:00"


class PassWatchTests(unittest.TestCase):
    def test_a_line_for_every_ball_lost(self):
        cuts = SimpleNamespace(log=[(100.,0,3.21,.5,"terlalu dekat"),(110.,1,None,1.,"tempat bola tidak diketahui"),(120.,0,16.,1.,"")],done=[(121.,1)])
        p,watch = SimpleNamespace(tracker=SimpleNamespace(teams=("Biru","Merah")),cuts=cuts),PassWatch()
        watch.poll(p,Board(),125.,2)
        self.assertEqual([[row[f] for f in PASS_FIELDS[1:]] for row in watch.rows],
                         [[2,"12:00","ARG","Biru",3.2,.5,NO,"terlalu dekat"],[2,"12:00","ESP","Merah","",1.,NO,"tempat bola tidak diketahui"],
                          [2,"12:00","ARG","Biru",16.,1.,YES,""]])
        self.assertTrue(watch.changed)
        self.assertEqual(cuts.log,[])


class SignalWatchTests(unittest.TestCase):
    def setUp(self):
        self.p = SimpleNamespace(tracker=SimpleNamespace(teams=("Biru","Merah")),weak=WeakSpots())
        self.board,self.watch = Board(),SignalWatch()

    def fire(self,t,team=0,kind=OUTRUN):
        self.p.weak.fired.append((t,kind,team,1,24.6,2,"penyerang"))
        self.poll(t+.5)

    def poll(self,now,goal=None,match=1):
        self.watch.poll(self.p,self.board,goal,now,match)

    def goal(self,now,before,tim="a",score=(1,0)):
        self.board.score = score
        self.poll(now,dict(detik_sebelum_papan=before,tim=tim,warna_a="Biru",warna_b="Merah",skor="-".join(map(str,score))))

    def results(self):
        return [r["jadi_gol"] for r in self.watch.rows]

    def test_a_signal_before_the_goal_of_that_team(self):
        self.fire(100.)
        row = self.watch.rows[0]
        self.assertEqual((row["tim"],row["warna"],row["sinyal"],row["jarak_gawang"],row["teman_ikut"],row["jadi_gol"]),
                         ("ARG","Biru","kalah lari",25,2,""))
        self.assertEqual(row["pemegang_bola"],"penyerang")
        self.goal(150.,48)
        self.assertEqual((row["jadi_gol"],row["detik_ke_gol"],row["skor_gol"]),(YES,2,"1-0"))
        self.assertEqual(self.p.weak.fired,[])

    def test_the_names_follow_the_order_of_the_board(self):
        self.board.order = -1
        self.fire(100.)
        self.assertEqual(self.watch.rows[0]["tim"],"ESP")

    def test_not_the_other_team_nor_an_old_signal(self):
        self.fire(80.)
        self.fire(100.,team=1)
        self.goal(150.,48)
        self.assertEqual(self.results(),["",""])
        self.poll(251.)
        self.assertEqual(self.results(),[NO,NO])

    def test_unknown_when_nobody_can_tell(self):
        self.fire(100.)
        self.goal(150.,48,tim="")                    # whose goal
        self.assertEqual(self.results(),[UNKNOWN])
        self.fire(200.)
        self.board.score = 3,0                      # corrected by the reader, no goal was seen
        self.poll(351.)
        self.assertEqual(self.results()[1],UNKNOWN)
        self.board.score = None
        self.fire(400.)
        self.poll(551.)
        self.assertEqual(self.results()[2],UNKNOWN)
        self.fire(600.)
        self.poll(610.,match=2)
        self.assertEqual(self.results()[3],UNKNOWN)

    def test_a_file_open_elsewhere_is_told_once_and_saved_later(self):
        with tempfile.TemporaryDirectory() as folder, AnalysisLogger(str(Path(folder)/"x.csv")) as logger:
            self.fire(100.)
            with patch.object(Path,"replace",side_effect=PermissionError("dipakai")), patch("builtins.print") as told:
                logger.write_signals(self.watch)
                logger.write_signals(self.watch)
            self.assertEqual((told.call_count,self.watch.changed),(1,True))
            logger.write_signals(self.watch)
            self.assertFalse(self.watch.changed)
            self.assertTrue((Path(folder)/"x_sinyal.csv").is_file())

    def test_file_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            with AnalysisLogger(str(Path(folder)/"x.csv")) as logger:
                self.fire(100.)
                logger.write_signals(self.watch)
                self.fire(101.,kind=BEHIND)
                self.fire(103.,team=1)
                self.goal(150.,48)
                self.poll(260.)
                self.assertTrue(self.watch.changed)
                logger.write_signals(self.watch)
                self.assertFalse(self.watch.changed)
                logger.write_goal(dict(tim="a",detik_sebelum_papan=48))
            with (Path(folder)/"x_sinyal.csv").open(encoding="utf-8") as file:
                self.assertEqual([r["jadi_gol"] for r in csv.DictReader(file)],[YES,YES,NO])
            self.assertEqual(list(Path(folder).glob("*.tmp")),[])
            text = signal_report(*by_signal(folder))
        self.assertIn("50% (1 dari 2 sinyal)",text)
        self.assertIn("Gol yang didahului sinyal: 1 dari 1",text)
        self.assertIn("Belum bisa disimpulkan",text)
        self.assertIn("Belum ada data",signal_report([],0))


class ShotWatchTests(unittest.TestCase):
    def setUp(self):
        self.p = SimpleNamespace(tracker=SimpleNamespace(teams=("Biru","Merah")),story=GoalStory())
        self.p.results = SimpleNamespace(results={})
        self.board,self.watch = Board(),ShotWatch()

    def shot(self,t,key="a",line=20.):
        self.p.story.done[t,key] = dict(jenis="LEWAT TENGAH",sisi="tengah",garis_bek=line)     # as from an older version
        self.poll(t+2)

    def poll(self,now,goal=None,match=1):
        self.watch.poll(self.p,self.board,goal,now,match)

    def goal(self,now,t,key="a",tim="a"):
        self.board.score = (1,0)
        self.p.story.goals.append((t,key,self.p.story.done.get((t,key))))
        self.poll(now,dict(detik_sebelum_papan=now-t,tim=tim,skor="1-0"))

    def results(self):
        return [r["jadi_gol"] for r in self.watch.rows]

    def test_only_the_shot_that_went_in(self):
        self.shot(100.)
        self.shot(104.,line=12.)
        self.shot(106.,"b")
        self.goal(140.,104.)
        self.assertEqual(self.results(),["",YES,""])
        self.poll(260.)
        self.assertEqual(self.results(),[NO,YES,NO])
        self.assertEqual([r["tim"] for r in self.watch.rows],["ARG","ARG","ESP"])

    def test_result_and_whether_only_the_keeper_was_left(self):
        self.p.story.done[100.,"a"] = dict(jenis="LOLOS",sisi="tengah",bek_depan=0.)
        self.poll(102.)
        self.assertEqual([(r["satu_lawan_satu"],r["hasil"]) for r in self.watch.rows],[("ya","")])
        self.p.results.results[100.,"a"] = "ditepis"        # clear only later
        self.poll(110.)
        self.assertEqual(self.watch.rows[0]["hasil"],"ditepis")

    def test_goal_whose_shot_was_noted_with_the_board(self):
        self.p.story.done[100.,"a"] = dict(jenis="UMPAN SILANG",sisi="kiri",garis_bek=9.)
        self.goal(145.,100.)
        self.assertEqual(self.results(),[YES])

    def test_unknown_when_nobody_can_tell(self):
        self.shot(100.)
        self.goal(140.,100.,tim="")
        self.shot(200.)
        self.p.story = GoalStory()              # teams recognised again
        self.poll(210.)
        self.assertEqual(self.results(),[UNKNOWN,UNKNOWN])
        self.p.story.done[100.,"a"] = dict(jenis="LEWAT TENGAH",sisi="tengah")     # from before a restart
        self.poll(211.)
        self.assertEqual(len(self.watch.rows),2)

    def test_file_and_report(self):
        with tempfile.TemporaryDirectory() as folder:
            with AnalysisLogger(str(Path(folder)/"x.csv")) as logger:
                self.shot(100.)
                self.shot(104.,line=12.)
                self.goal(140.,104.)
                self.poll(260.)
                logger.write_signals(self.watch,"tembakan",SHOT_FIELDS)
            text = shot_report(by_shot(folder))
        self.assertRegex(text,r"garis bek saat tembakan \(m\) +12\.0 \(1\) +20\.0 \(1\)")
        self.assertIn("baru 1 gol",text)
        self.assertIn("Belum ada data",shot_report([]))


if __name__ == "__main__":
    unittest.main()
