import json
import unittest

from attack_grade import quality_text
from chance_tracker import goal_text
from goal_pattern import GoalStory, story_columns, story_text
from match_memory import restore, snapshot
from ringkasan import goals_html, ways_verdict
from test_attack_grade import match


def play(points,attackers=(),defenders=(),until=None,start=100.,turned=False,story=None):
    """points: (seconds, u, v) of the ball, joined by straight lines at five pictures a second.

    attackers and defenders are functions of the time that give (u, v).
    """
    story = story or GoalStory()
    turn = (lambda x,y:(105-x,68-y)) if turned else (lambda x,y:(x,y))
    for n in range(round(5*(until or points[-1][0]+2))+1):
        t = n/5
        ball = next(((u+(w-u)*(t-a)/(b-a),v+(z-v)*(t-a)/(b-a)) for (a,u,v),(b,w,z) in zip(points,points[1:]) if a<=t<=b),None)
        men = [(team,*turn(*man(t)),(team,k)) for team,group in enumerate((attackers,defenders)) for k,man in enumerate(group)]
        story.observe(start+t,ball and turn(*ball),men,[p[1:3] for p in men])
    return story


def told(story,t,distance=12.,key="a",direction=1,shots=(),corners=()):
    return story.describe(100+t,key,direction,distance,shots,corners)


stay = lambda u,v:lambda t:(u,v)
MEN = [stay(90,30),stay(91,38)]
BACKS = [stay(92,31),stay(93,36),stay(94,40),stay(101,34)]


class StoryTests(unittest.TestCase):
    def test_cross_from_either_side(self):
        """BRA against MEX, minute 68: from the right touchline to the middle within a second."""
        for v,side in ((60,"kanan"),(8,"kiri")):
            story = told(play([(0,45,34),(6,80,v),(8,84,v),(9,92,34),(9.6,97,34)],MEN,BACKS),9.4)
            self.assertEqual((story["jenis"],story["sisi"]),("UMPAN SILANG",side))
            self.assertEqual((story["penyerang_kotak"],story["bek_kotak"]),(2,4))
        # Seen by the team that attacks the other way it is the same.
        story = told(play([(0,45,34),(6,80,60),(8,84,60),(9,92,34),(9.6,97,34)],turned=True),9.4,direction=-1)
        self.assertEqual((story["jenis"],story["sisi"]),("UMPAN SILANG","kanan"))

    def test_dribble_inside_is_no_cross(self):
        self.assertEqual(told(play([(0,45,34),(4,82,58),(8,90,38),(9,96,35)]),8.8)["jenis"],"TUSUKAN SAYAP")

    def test_ball_behind_the_defence(self):
        """MEX against BRA, minute 66: 26 metres in under two seconds, and nobody left in front."""
        ball = [(0,45,56),(4,50,56),(5.6,76,42),(8,90,33),(8.4,97,34)]
        story = told(play(ball,[lambda t:(48+4*t,40)],[lambda t:(58+t,50),lambda t:(55+t,38),stay(101,34)]*2),8.2)
        self.assertEqual((story["jenis"],story["bek_depan"]),("UMPAN TEROBOSAN",0))
        self.assertLessEqual(story["cepat"],5)
        self.assertIn("bek BRA semua sudah terlewati",story_text(story,"MEX","BRA"))
        self.assertEqual(told(play(ball,[lambda t:(48+4*t,40)],BACKS[:3]+[stay(95,30)]),8.2)["jenis"],"BOLA PANJANG")

    def test_a_shot_is_not_a_long_ball(self):
        story = told(play([(0,45,34),(10,78,34),(11,104,34)]),10.1,27.)
        self.assertEqual(story["jenis"],"TEMBAKAN JAUH")
        self.assertEqual(told(play([(0,60,34),(10,90,34),(10.5,104,34)]),10.1)["jenis"],"LEWAT TENGAH")

    def test_corner_and_rebound(self):
        tape = play([(0,60,34),(10,90,34)])
        self.assertEqual(told(tape,9,corners=[(101.,"a")])["jenis"],"SEPAK POJOK")
        self.assertNotEqual(told(tape,9,corners=[(101.,"b")])["jenis"],"SEPAK POJOK")
        self.assertEqual(told(tape,9,shots=[(105.,"a",9.),(109.,"a",9.)])["jenis"],"BOLA PANTUL")

    def test_nothing_before_a_break_belongs_to_it(self):
        story = play([(0,45,34),(3,50,34)],until=3)
        story.observe(103.5,None,(),(),True)
        for _ in range(5):
            story.observe(104.,None,(),(),True)
        self.assertEqual(sum(row[2] is None for row in story.tape),1)
        play([(0,80,34),(4,95,34)],start=105.,story=story)
        self.assertIsNone(told(story,8.8)["cepat"])
        # Pictures without anybody, while the camera races along, are no break.
        story = play([(0,45,34),(3,50,34)],until=3)
        story.observe(103.2,None,(),())
        play([(0,60,34),(3,90,34)],start=103.4,story=story)
        self.assertIsNotNone(told(story,6.2)["cepat"])

    def test_one_wrong_sighting_is_no_pass(self):
        for t,spot in ((3.,(95,34)),(6.,(35,34)),(7.,(80,5))):
            story = play([(0,60,34),(10,92,34)])
            n = next(i for i,row in enumerate(story.tape) if row[0]>=100+t)
            story.tape[n] = (story.tape[n][0],spot,*story.tape[n][2:])
            self.assertEqual(told(story,9.8)["jenis"],"LEWAT TENGAH",spot)

    def test_ends_changed_before_the_board_did(self):
        story = GoalStory()
        real = story.observe
        story.observe = lambda *row:real(*row,way=1)
        play([(0,45,34),(6,80,60),(8,84,60),(9,92,34),(9.6,97,34)],story=story)
        self.assertEqual(story.goal(109.4,"a",-1,(),())["jenis"],"UMPAN SILANG")
        story.swapped()
        self.assertNotEqual(told(story,9.4,direction=-1)["jenis"],"UMPAN SILANG")

    def test_runners(self):
        story = told(play([(0,60,34),(8,95,34)],[lambda t:(60+5*t,34),*MEN],[lambda t:(80+t,30),lambda t:(81+t,36),lambda t:(79+t,40)]),7.8)
        self.assertEqual((story["lari_penyerang"],story["lari_bek"]),(5,1))
        self.assertIn("ENG lari 5 m/detik, bek SWE hanya 1",story_text(story,"ENG","SWE"))

    def test_too_little_seen(self):
        story = told(play([(0,60,34),(8,95,34)],[lambda t:(60+5*t,34)],BACKS),7.8)
        self.assertIsNone(story["lari_penyerang"])
        self.assertIsNone(told(GoalStory(),5))
        self.assertEqual(story_text(None),"")
        self.assertEqual(set(story_columns(None,"","").values()),{""})
        self.assertEqual(list(story_columns(None,"","")),list(story_columns(told(play([(0,60,34),(8,95,34)]),7.8),"a","b")))


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.p = match(shots=[(109.4,"a")])
        play([(0,45,34),(6,80,60),(8,84,60),(9,92,34),(9.6,97,34)],MEN,BACKS,story=self.p.story)

    def test_shot_becomes_a_goal(self):
        p = self.p
        p.story.follow(p.shots.done,(),1,110.)
        self.assertEqual(p.story.done,{})                   # the ball is still on its way
        p.story.follow(p.shots.done,(),None,112.)
        self.assertEqual(p.story.done,{})                   # who attacks where is not sure
        p.story.follow(p.shots.done,(),1,112.)
        self.assertEqual(p.story.goal(110.,"a",1,p.shots.done,())["jenis"],"UMPAN SILANG")
        self.assertIsNone(p.story.goal(20.,"b",1,p.shots.done,()))
        columns = p.quality_report(200)[0]
        self.assertEqual((columns["pola_gol_a"],columns["pola_tembakan_a"],columns["pola_gol_b"]),("umpan silang 1","umpan silang 1",""))
        self.assertIn("POLA GOL:  BRA umpan silang 1",quality_text(columns,("BRA","MEX")))
        again = match()
        restore(again,json.loads(json.dumps(snapshot(p),default=float)),1000,True)
        self.assertEqual(again.story.stats(2000)["pola_gol_b"],"umpan silang 1")

    def test_goal_without_a_shot_seen(self):
        p = self.p
        self.assertIsNone(p.story.goal(109.4,"a",None,(),()))
        p.shots.done[:] = [(109.4,"a",float("inf"))]        # added by the board, distance unknown
        self.assertEqual(p.story.goal(109.4,"a",1,p.shots.done,())["jenis"],"UMPAN SILANG")
        p.story.follow(p.shots.done,(),1,115.)
        self.assertEqual(p.story.stats(200)["pola_tembakan_a"],"umpan silang 1")
        play([(0,60,34),(8,95,34)],start=200.,story=p.story)
        p.shots.done.append((207.8,"a",float("inf")))
        p.story.follow(p.shots.done,(),1,212.)
        self.assertEqual(p.story.done[207.8,"a"]["jenis"],"LEWAT TENGAH")
        # A shot saved seconds earlier is not the goal.
        self.assertIsNot(p.story.goal(213.,"a",1,p.shots.done,()),p.story.done[207.8,"a"])

    def test_words(self):
        row = dict(pencetak="BRA",skor="1-0",tim="",cara_gol="umpan silang dari kanan")
        self.assertIn("Pola: umpan silang dari kanan.",goal_text(row))
        self.assertEqual(ways_verdict(dict(names=("BRA","MEX"),ways=["umpan silang 2",""])),"Tembakan BRA: umpan silang 2.")
        goals = [dict(nama_1="BRA",nama_2="MEX",skor="1-0",menit="66:04",pencetak="BRA",cara_gol="umpan silang"),
                 dict(skor="1-1",cara_gol=""),dict(skor="1-0")]
        text = goals_html(goals)
        self.assertEqual(text.count("<li>"),2)              # the last one is from an older file
        self.assertIn("BRA 1-0 MEX (menit 66:04): gol BRA, umpan silang",text)
        self.assertEqual(goals_html(goals[2:]),"")


if __name__ == "__main__":
    unittest.main()
