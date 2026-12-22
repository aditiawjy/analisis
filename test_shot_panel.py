import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

from shot_panel import PanelReader, parse_shots


def line(text):
    return "left\ttop\theight\tconf\ttext\n" + "".join(
        f"{i*100}\t30\t16\t90\t{word}\n" for i, word in enumerate(text.split()))


class PanelTests(unittest.TestCase):
    def test_only_total(self):
        self.assertEqual(parse_shots(line("8 Total Shots 5")), (8,5))
        self.assertEqual(parse_shots(line("0 Jumlah Tembakan 11")), (0,11))
        for title in ("Shots on Target", "Blocked Shots", "Tembakan Tepat Sasaran"):
            self.assertIsNone(parse_shots(line(f"3 {title} 1")))

    def test_two_frames_and_new_match(self):
        live = SimpleNamespace(tesseract=True, board=SimpleNamespace(number=1), official=("", ""))
        reader = PanelReader()
        worker = Mock()
        worker.submit.side_effect = lambda *args: Future()
        self.assertIsNone(reader.poll(worker, live, None, 0, False))
        reader.pending.set_result((8,5))
        self.assertIsNone(reader.poll(worker, live, None, 1, False))
        reader.pending.set_result((8,5))
        self.assertEqual(reader.poll(worker, live, None, 2, False), (8,5))
        live.official = (8,5)
        reader.poll(worker, live, None, 3, False)
        reader.pending.set_result((10,5))
        live.board.number = 2
        self.assertIsNone(reader.poll(worker, live, None, 4, False))
        self.assertIsNone(reader.candidate)

class TargetTests(unittest.TestCase):
    def test_combined(self):
        from shot_panel import parse_panel
        self.assertEqual(parse_panel(line("8 (3) Shots (On Target) 5 (1)")),
                         {"official":(8,5),"sot":(3,1)})
        self.assertIsNone(parse_panel(line("8 (9) Shots (On Target) 5 (1)"))["sot"])

    def test_separate(self):
        from shot_panel import parse_panel
        for name in ("Shots on Target","Tembakan Tepat Sasaran","Shots on Goal"):
            self.assertEqual(parse_panel(line("0 "+name+" 2")),{"official":None,"sot":(0,2)})
        for name in ("Shots off Target","Blocked Shots","Total Shots","Shots"):
            self.assertIsNone(parse_panel(line("3 "+name+" 1"))["sot"])

    def test_consensus(self):
        live = SimpleNamespace(tesseract=True, board=SimpleNamespace(number=1), official=("", ""), sot=("", ""))
        reader = PanelReader()
        worker = Mock()
        worker.submit.side_effect = lambda *args: Future()
        values = {"official":(8,5),"sot":(3,1)}
        reader.poll(worker,live,None,0,False)
        reader.pending.set_result(values)
        self.assertIsNone(reader.poll(worker,live,None,1,False))
        reader.pending.set_result(values)
        self.assertEqual(reader.poll(worker,live,None,2,False),values)
        live.sot = (3,1)
        live.official = (8,5)
        reader.poll(worker,live,None,3,False)
        reader.pending.set_result({"sot":(2,0),"official":None})
        self.assertIsNone(reader.poll(worker,live,None,5,False))

    def test_video_trajectory(self):
        from radar import TeamEvents
        for y,expected in [(180,1),(200,0)]:
            e=TeamEvents()
            for t,x in [(0,440),(.25,490)]:
                e.observe(t, {"putih":[(440,y-9)],"merah":[]}, (x,y), (570,180), "NZL vs QAT", 1)
            self.assertEqual(e.sot_candidates["home"],expected)
            self.assertEqual(e.sot_candidates["away"],0)

    def test_merged_text_and_low_number_confidence(self):
        from shot_panel import parse_panel
        data = line("3 Shotson Target 1")
        self.assertEqual(parse_panel(data)["sot"],(3,1))
        self.assertIsNone(parse_panel(data.replace("\t90\t3","\t15\t3"))["sot"])

    def test_dashboard_values(self):
        from dashboard import Dashboard, DASH
        from tkinter import Tk
        root = Tk()
        root.withdraw()
        try:
            panel = Dashboard(root)
            panel.render({"detik_sejak_mulai":5,"sot_home":0,"sot_away":2,"sumber_sot":"OCR",
                          "sot_video_home":1,"resmi_home":6,"resmi_away":4})
            for key, value in (("sot_home",0),("sot_away",2),("sot_video_home",1),("resmi_home",6)):
                self.assertEqual(str(panel.values[key].cget("text")),str(value))
            panel.render({"detik_sejak_mulai":6})
            self.assertEqual(panel.values["sot_home"].cget("text"),DASH)
        finally:
            root.destroy()
