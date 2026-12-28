import json
import unittest
from itertools import product
from unittest.mock import Mock, patch

from attack_grade import attack_grade, attack_grade_text, lane, lane_stats, leak, pattern, quality_text
from defense_grade import grade, grade_text
from defense_tracker import Attack
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from monitor_video import ReportClock, ScoreTracker, TempoTracker
from scoreboard_reader import unbroken
from ringkasan import attack_seen, grade_seen, push_verdict, summed


def attack(t,key,y=None,result="gagal",side=None):
    a = Attack(side or (1 if key=="a" else -1),t-4,t-6,())
    a.ended,a.result,a.best = t,result,90.
    a.entered = t if result=="masuk" else None
    if y is not None:
        a.wide = [y]
    return t,key,"serangan",a


def match(attacks=(),shots=(),goals=()):
    p = MatchPatterns()
    p.reset(("Merah","Putih"))
    p.attacks.done = list(attacks)
    p.shots.done = [(t,key,10.) for t,key in shots]
    for t,key in goals:
        p.weak.conceded(t,key)
    return p


class GradeTests(unittest.TestCase):
    def test_attack_verdicts(self):
        self.assertEqual(attack_grade(3,3,2,2,1)[0],"")
        self.assertEqual(attack_grade(8,7,4,1,0)[0],"TAJAM")
        self.assertEqual(attack_grade(8,7,1,0,0)[0],"BIASA")        # in the box often, nothing done with it
        self.assertEqual(attack_grade(10,3,0,0,0)[0],"TUMPUL")
        self.assertEqual(attack_grade(10,3,1,1,1)[0],"BIASA")       # few chances, but one went in
        self.assertEqual(attack_grade(3,1,5,2,2)[0],"TAJAM")

    def test_goals_count_for_the_defence(self):
        """RMA on 23 December 2026: two goals from five shots, while three attacks were followed."""
        self.assertEqual(grade(3,0,5,1,2,2)[0],"RAPUH")
        self.assertEqual(grade(10,3,1,0,1)[0],"KUAT")
        self.assertEqual(grade(10,3,1,0,1,1)[0],"BIASA")
        self.assertEqual(grade(30,12,6,0,3,2)[0],"BIASA")           # two in a very long match
        self.assertIn("kebobolan 2 gol",grade(3,0,5,1,2,2)[1])

    def test_verdict_does_not_come_and_go(self):
        self.assertEqual(grade(5,3,2,0,3)[0],"RAPUH")
        self.assertEqual(grade(6,3,2,0,3)[0],"BIASA")
        self.assertEqual(grade(6,3,2,0,3,before="RAPUH")[0],"RAPUH")
        self.assertEqual(grade(12,5,2,0,3,before="RAPUH")[0],"KUAT")
        self.assertEqual(grade(8,4,0,0,0)[0],"BIASA")
        self.assertEqual(grade(8,4,0,0,0,before="KUAT")[0],"KUAT")
        self.assertEqual(grade(8,4,0,0,0,1,before="KUAT")[0],"BIASA")
        self.assertEqual(attack_grade(8,4,1,0,0,"TUMPUL")[0],"TUMPUL")
        self.assertEqual(attack_grade(8,4,1,1,0,"TUMPUL")[0],"BIASA")


    def test_asking_again_gives_the_same_answer(self):
        """The screen asks every two seconds, the report every fifteen."""
        self.assertEqual(grade(8,6,4,0,0,before="KUAT")[0],"RAPUH")
        for tried,entered,shots,free,goals,known in product((3,4,8,13),range(0,14,2),range(6),(0,2,5),range(3),
                                                            ({},dict(board=0,minute=70),dict(board=2,minute=50),dict(board=2,minute=70))):
            if entered<=tried:
                for word in ("","KUAT","BIASA","RAPUH"):
                    first = grade(tried,entered,shots,0,free,goals,before=word,**known)[0]
                    self.assertEqual(grade(tried,entered,shots,0,free,goals,before=first,**known)[0],first)
                for word in ("","TUMPUL","BIASA","TAJAM"):
                    first = attack_grade(tried,entered,shots,shots//2,goals,word,**known)[0]
                    self.assertEqual(attack_grade(tried,entered,shots,shots//2,goals,first,**known)[0],first)


class BoardTests(unittest.TestCase):
    """Most matches are joined after half-time, when the score already says a lot."""
    def test_goals_from_before_watching(self):
        self.assertEqual(grade(0,0,0,0,0,board=3,minute=64),("RAPUH",["kebobolan 3 gol"]))      # ENG 0-3 SRB
        self.assertEqual(attack_grade(0,0,0,board=3,minute=64),("TAJAM",["3 gol"]))
        self.assertEqual([grade(6,3,0,0,0,board=2,minute=m)[0] for m in (50,80,None)],["RAPUH","BIASA","BIASA"])
        self.assertEqual(grade(6,5,0,0,0,board=2,minute=80)[0],"RAPUH")
        self.assertEqual((grade(8,2,0,0,0,board=1,minute=80)[0],grade(8,2,0,0,0,board=0,minute=80)[0]),("BIASA","KUAT"))

    def test_an_hour_on_the_clock_takes_nothing_back_at_once(self):
        self.assertEqual([grade(6,3,0,0,0,board=2,minute=m,before="RAPUH")[0] for m in (61,85)],["RAPUH","BIASA"])
        self.assertEqual([attack_grade(4,4,2,0,0,"TAJAM",0,m)[0] for m in (61,85)],["TAJAM","BIASA"])

    def test_a_clean_sheet_late_in_the_match(self):
        """SRB led 3-0, was called weak after four attacks and still after 91 minutes."""
        self.assertEqual(grade(4,4,2,0,2)[0],"RAPUH")
        self.assertEqual(grade(4,4,1,0,3,board=0,minute=30)[0],"RAPUH")
        self.assertEqual(grade(4,4,1,0,3,board=0,minute=74)[0],"BIASA")
        self.assertEqual(grade(6,6,4,0,5,board=0,minute=91)[0],"BIASA")
        self.assertEqual(attack_grade(4,4,2,0,0,board=0,minute=74)[0],"BIASA")

    def test_report_takes_the_score_in_the_order_of_the_teams(self):
        board = ScoreTracker()
        board.names,board.score,board._clock_seconds = ("ENG","SRB"),(0,3),74*60+5
        for order,expected in ((1,(0,3,74)),(-1,(3,0,74))):
            p = match()
            clock = ReportClock(p,TempoTracker(),Mock(),0,board)
            with patch.object(board,"team_source",return_value=(order,"Manual")):
                clock.tick(15)
            self.assertEqual(p.board,expected)
            with patch.object(board,"team_source",return_value=(None,"")):
                clock.tick(30)
            self.assertEqual(p.board,expected)      # still the same match
        # Counters that began after the old match had gone are kept, its score is not.
        p.tracker.locked_at,p.began,board.left_at = 32,31,30
        clock.next_match(TempoTracker(),40)
        self.assertTrue(p.resumed)
        self.assertIsNone(p.board)

    def test_name_with_a_mark_in_between(self):
        self.assertEqual([unbroken(t) for t in ("GE -R","GER","WW O","MO5","NAPOLI","")],["GER","GER","WW O","MO5","NAPOLI",""])

    def test_board_reaches_both_teams_the_right_way_round(self):
        p = match([attack(t,"b",34,"masuk") for t in (10,30,50,70)],shots=[(11,"b")])
        p.board = 3,0,74                # a leads
        columns,push,guard = p.quality_report(100.)
        self.assertEqual([push[0][0],guard[1][0],guard[0][0]],["TAJAM","RAPUH","BIASA"])
        self.assertEqual((columns["gol_papan_a"],columns["menit_papan"]),(3,74))
        signs = p.weak.judge(p,100.)
        self.assertEqual((signs[0][0],signs[1][0]),([],["bek"]))
        stats = {**columns,**p.attacks.stats(100.),**p.shots.stats(100.),**p.results.stats(100.,p.shots.done),
                 **p.mistakes.stats(100.),**p.weak.stats(100.)}
        rows = [{k:str(v) for k,v in stats.items()}]
        self.assertEqual((grade_seen(rows,"b"),attack_seen(rows,"a")[0]),(guard[1],"TAJAM"))
        p.reset(("Merah","Putih"))
        self.assertIsNone(p.board)
        self.assertEqual(p.board_stats()["gol_papan_a"],"")


class LaneTests(unittest.TestCase):
    def test_left_and_right_as_the_attackers_see_them(self):
        for side,y,name in ((1,10,0),(1,34,1),(1,60,2),(-1,10,2),(-1,60,0)):
            a = Attack(side,0.,None,())
            a.note_place(80 if side==1 else 25,y)
            self.assertEqual(lane(a),name,(side,y))

    def test_the_ball_in_the_box_does_not_hide_the_wing(self):
        a = Attack(1,0.,None,())
        for x,y in ((75,60),(82,62),(95,40),(97,34),(98,33),(99,32)):
            a.note_place(x,y)
        self.assertEqual(lane(a),2)
        self.assertIsNone(lane(Attack(1,0.,None,())))

    def test_way_of_attacking_and_side_of_the_leak(self):
        done = [attack(t,"a",60,"masuk") for t in (10,20,30)]+[attack(40,"a",34),attack(50,"a")]
        stats = lane_stats(done,99)
        self.assertEqual([stats[f"lewat_{k}_a"] for k in ("kiri","tengah","kanan")],[0,1,3])
        stats.update(detik_ke_kotak_a=5.,detik_terukur_a=3)
        self.assertEqual(pattern(stats,"a"),"cepat, lewat sayap kanan")
        self.assertEqual(pattern({**stats,"detik_terukur_a":1},"a"),"lewat sayap kanan")     # one is no habit
        self.assertEqual(leak(stats,"b"),"kiri")        # the defenders stand the other way round
        self.assertEqual((leak(stats,"a"),lane_stats(done,15)["lewat_kanan_a"]),("",1))
        even = lane_stats([attack(t,"a",y) for t,y in ((1,10),(2,10),(3,34),(4,60),(5,60))],99)
        self.assertEqual(pattern({**even,"detik_ke_kotak_a":"","detik_terukur_a":0},"a"),"")


class AppTests(unittest.TestCase):
    def test_report_from_the_match(self):
        p = match([attack(t,"a",60,"masuk") for t in (10,30,50,70)]+[attack(t,"b",34) for t in (20,40,60,80,90)],
                  shots=[(11,"a"),(31,"a")],goals=[(12,"b")])
        columns,push,guard = p.quality_report(100.)
        self.assertEqual([w for w,_ in push],["TAJAM","TUMPUL"])
        self.assertEqual([w for w,_ in guard],["KUAT","RAPUH"])
        self.assertEqual((columns["sampai_kotak_a"],columns["serangan_lengkap_a"]),(4,4))
        self.assertEqual(quality_text(columns,("GER","BRA")),
                         "SERANGAN:  GER TAJAM (lewat sayap kanan)   |   BRA TUMPUL (lewat tengah)\n"
                         "PERTAHANAN:  GER KUAT   |   BRA RAPUH (sering ditembus dari kiri)\n"
                         "KIPER:  BRA BIASA (1 gol dari 3 tembakan ke kiper)")
        self.assertIn("1 gol, 4 dari 4 serangan masuk kotak",attack_grade_text("GER",push[0]))
        self.assertTrue(grade_text("BRA",guard[1],"kiri").endswith("sering ditembus dari kiri"))

    def test_box_entries_without_a_followed_attack_count_too(self):
        p = match([attack(t,"b") for t in (10,30,50,70)])
        self.assertEqual(p.quality_report(200.)[2][0][0],"KUAT")
        p.entries.events = [(t,"b") for t in (90,110,130,150)]
        p.entries.origins = {t:[((t-1,1),),1] for t,_ in p.entries.events}
        self.assertEqual(p.quality_report(200.)[0]["serangan_lengkap_b"],8)
        self.assertEqual(p.quality_report(200.)[2][0][0],"KUAT")            # kept: four of eight
        p.reset(("Merah","Putih"))
        self.assertEqual(p.verdicts,(("",""),("","")))
        self.assertEqual(quality_text(p.quality_report(1.)[0],("A","B")),"")

    def test_sides_survive_a_restart(self):
        p = match([attack(10,"a",60,"masuk"),attack(20,"b")])
        data = json.loads(json.dumps(snapshot(p),default=float))
        q = match()
        restore(q,data,100.)
        self.assertEqual([lane(a) for *_,a in q.attacks.done],[2,None])
        data["attacks"] = [row[:11] for row in data["attacks"]]     # saved by an older version
        q = match()
        restore(q,data,0.)
        self.assertEqual([lane(a) for *_,a in q.attacks.done],[None,None])

    def test_a_shot_judged_again_is_not_a_restart(self):
        row = lambda shots,aimed:dict(tembakan_a_laga=str(shots),tembakan_tepat_a_laga=str(aimed))
        self.assertEqual(summed([row(6,5),row(6,4)],"tembakan_tepat_a_laga"),4)
        self.assertEqual(summed([row(6,5),row(6,4),row(0,0),row(2,1)],"tembakan_tepat_a_laga"),5)
        self.assertEqual(summed([row(1,1)],"tidak_ada"),0)

    def test_summary_page(self):
        p = match([attack(t,"a",60,"masuk") for t in (10,30,50,70)],shots=[(11,"a"),(31,"a")],goals=[(12,"b")])
        columns,_,guard = p.quality_report(100.)
        stats = {**columns,**p.attacks.stats(100.),**p.shots.stats(100.),**p.results.stats(100.,p.shots.done),
                 **p.mistakes.stats(100.),**p.weak.stats(100.)}
        rows = [{k:str(v) for k,v in stats.items()}]
        self.assertEqual(grade_seen(rows,"b"),guard[1])
        found = attack_seen(rows,"a")
        self.assertEqual((found[0],found[2]),("TAJAM","lewat sayap kanan"))
        text = push_verdict(dict(names=("GER","BRA"),pushes=[found,attack_seen(rows,"b")]))
        self.assertTrue(text.startswith("Serangan GER tajam (lewat sayap kanan): 1 gol"))
        self.assertIsNone(attack_seen([{}],"a"))
        self.assertEqual(push_verdict(dict(names=("GER","BRA"),pushes=[None,None])),"")


if __name__ == "__main__":
    unittest.main()
