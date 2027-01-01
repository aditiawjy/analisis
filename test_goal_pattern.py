import goal_pattern
import json
import unittest

from attack_grade import quality_text
from chance_tracker import goal_text
from goal_pattern import GoalStory, story_columns, story_text
from match_memory import restore, snapshot
from ringkasan import goals_html, ways_verdict
from test_attack_grade import match


def play(points,attackers=(),defenders=(),until=None,start=100.,turned=False,story=None,plate=None):
    """points: (seconds, u, v) of the ball, joined by straight lines at five pictures a second.

    attackers and defenders are functions of the time that give (u, v).
    """
    story = story or GoalStory()
    turn = (lambda x,y:(105-x,68-y)) if turned else (lambda x,y:(x,y))
    for n in range(round(5*(until or points[-1][0]+2))+1):
        t = n/5
        ball = next(((u+(w-u)*(t-a)/(b-a),v+(z-v)*(t-a)/(b-a)) for (a,u,v),(b,w,z) in zip(points,points[1:]) if a<=t<=b),None)
        men = [(team,*turn(*man(t)),(team,k)) for team,group in enumerate((attackers,defenders)) for k,man in enumerate(group)]
        name = plate(t) if plate else None
        story.observe(start+t,ball and turn(*ball),men,[p[1:3] for p in men],plates=(99,name) if turned else (name,99))
    return story


def told(story,t,distance=12.,key="a",direction=1,shots=(),corners=()):
    return story.describe(100+t,key,direction,distance,shots,corners)


stay = lambda u,v:lambda t:(u,v)
MEN = [stay(90,30),stay(91,38)]
BACKS = [stay(92,31),stay(93,36),stay(94,40),stay(101,34)]


class AloneTests(unittest.TestCase):
    def rows(self,*near):
        return [(i*.25,(90.,30.),(),((90.5,30.),(90.+gap,30.),(70.,40.)),1,(None,None)) for i,gap in enumerate(near)]

    def test_a_defender_who_vanishes_behind_the_shooter_was_there(self):
        """MAR - CZE, 23 December 2026, picture 1724."""
        self.assertIs(goal_pattern.alone(self.rows(2.2,2.2,2.1,6.7,8.2),1.),False)
        self.assertIs(goal_pattern.alone(self.rows(6.,6.,6.,6.7,8.2),1.),True)
        self.assertIsNone(goal_pattern.alone(self.rows(6.,6.),1.))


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

    def test_the_pass_before_the_shot_is_no_long_shot(self):
        """AUS - KOR, 31 December 2026, 43:30: the pass of LEE from 24 metres was told as the shot."""
        story = GoalStory()
        shot = 110.1,"a"
        story.done[shot] = told(play([(0,45,34),(10,78,34),(11,104,34)]),10.1,27.)
        story.goals.append((*shot,story.done[shot]))
        self.assertEqual(story.done[shot]["jenis"],"TEMBAKAN JAUH")
        story.passed(shot)
        story.passed(shot)
        story.passed((1.,"b"))          # not described
        self.assertEqual((story.goals[0][2]["jenis"],story.goals[0][2]["jarak"]),("LEWAT TENGAH",None))
        self.assertTrue(story_text(story.goals[0][2]).startswith("lewat tengah"))

    def test_corner_and_rebound(self):
        tape = play([(0,60,34),(10,90,34)])
        self.assertEqual(told(tape,9,corners=[(101.,"a")])["jenis"],"SEPAK POJOK")
        self.assertNotEqual(told(tape,9,corners=[(101.,"b")])["jenis"],"SEPAK POJOK")
        self.assertEqual(told(tape,9,shots=[(105.,"a",9.),(109.,"a",9.)])["jenis"],"BOLA PANTUL")

    def test_corner_whose_ball_was_not_seen(self):
        """BEL - SWE, 30 December 2026, 40:51: the goal came four seconds after the corner, without a pattern."""
        story = told(GoalStory(),5,corners=[(101.,"a")])
        self.assertEqual(story_text(story,"SWE","BEL"),"sepak pojok")
        self.assertEqual(list(story_columns(story,"","")),list(story_columns(None,"","")))
        self.assertIsNone(told(GoalStory(),5,corners=[(101.,"b")]))
        self.assertIsNone(told(GoalStory(),25,corners=[(101.,"a")]))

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
        story.observe = lambda *row,**more:real(*row,way=1,**more)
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


    def test_run_with_the_ball(self):
        """ENG against NED, minute 60: from the halfway line, always the same name on the plate."""
        run = [(0,50,34),(6,95,38)]
        for turned in (False,True):
            way = -1 if turned else 1
            self.assertEqual(told(play(run,turned=turned,plate=lambda t:4),5.8,direction=way)["jenis"],"LARI SENDIRI")
            # Several players did it together, or nobody knows.
            self.assertEqual(told(play(run,turned=turned,plate=lambda t:int(t/1.5)),5.8,direction=way)["jenis"],"SERANGAN CEPAT")
            self.assertEqual(told(play(run,turned=turned),5.8,direction=way)["jenis"],"SERANGAN CEPAT")
        # A plate read wrong for a moment is no other player.
        self.assertEqual(told(play(run,plate=lambda t:7 if 3<=t<3.3 else 4),5.8)["jenis"],"LARI SENDIRI")
        # The name is up from the pass on, but the ball flew most of the way.
        story = told(play([(0,45,34),(3,50,34),(4.6,76,34),(6.6,90,34)],plate=lambda t:4 if t>3 else 1),6.4)
        self.assertNotEqual(story["jenis"],"LARI SENDIRI")

    def test_short_pass_behind_the_defence(self):
        """VAL against PSG, minute 68: only ten metres forward, but it took out three defenders."""
        ball = [(0,60,19),(4,74,18),(5.2,84,30),(8,90,32)]
        line = [stay(78,20),stay(79,26),stay(78,32),stay(101,34)]
        story = told(play(ball,MEN,line),7.8)
        self.assertEqual((story["jenis"],story["sisi"]),("UMPAN TEROBOSAN","kiri"))
        self.assertNotEqual(told(play(ball,MEN,BACKS),7.8)["jenis"],"UMPAN TEROBOSAN")

    def test_pass_before_a_new_attack(self):
        """BAR against VAL, minute 88: the ball behind the defence came back out before the shot."""
        ball = [(0,55,34),(1,57,34),(2.6,84,40),(4.6,76,42),(7,89,30)]
        self.assertNotIn(told(play(ball),6.8)["jenis"],("UMPAN TEROBOSAN","BOLA PANJANG"))

    def test_long_ball_along_the_wing_is_no_cross(self):
        """SVN against SVK, minute 69: it only came past the wing on its way to the middle."""
        ball = [(0,45,18),(2,54,8),(4,84,25),(6.5,98,30)]
        self.assertIn(told(play(ball),6.3)["jenis"],("UMPAN TEROBOSAN","BOLA PANJANG"))

    def test_past_everybody(self):
        story = told(play([(0,60,34),(10,91,34)],MEN,[stay(70,30),stay(71,38),stay(69,34),stay(101,34)]),9.8)
        self.assertEqual(story["jenis"],"LOLOS")
        self.assertNotIn("terlewati",story_text(story))

    def test_kick_before_the_ball_lay_in_the_goal(self):
        """JPN against KOR, minute 31: the ball lay in the net for seconds before the celebration."""
        story = play([(0,60,34),(8,92,34),(8.4,104,35),(12,104,35)],until=12)
        self.assertAlmostEqual(story.kick(112.,"a",1),108.,delta=.3)
        # The celebration begins at the moment of the goal itself.
        story.observe(112.2,None,(),(),True)
        self.assertAlmostEqual(story.kick(112.2,"a",1),108.,delta=.3)
        self.assertEqual(story.goal(112.2,"a",1,(),())["jenis"],"LEWAT TENGAH")
        # Without the ball in the goal the last picture counts, also right before a break.
        story = play([(0,60,34),(8,92,34)],until=8)
        story.observe(108.2,None,(),(),True)
        self.assertIsNotNone(story.goal(108.2,"a",1,(),()))
        # Along the goal line it was a pass.
        story = play([(0,80,60),(3,104,56),(6,104,34)],until=6)
        self.assertEqual(story.kick(106.,"a",1),106.)


class RecordingTests(unittest.TestCase):
    """Found in recordings of PES: two goals that were told wrong or not at all."""

    def test_shot_noted_before_the_ball_flew(self):
        """ATM against LIL, minute 76: struck from 21 metres, noted while still at the foot."""
        tape = play([(0,60,34),(8,84,33),(8.5,99,28),(8.7,104,28)])
        self.assertEqual(told(tape,8.2,distance=17.)["jenis"],"TEMBAKAN JAUH")
        self.assertEqual(told(play([(0,60,34),(8,93,33),(8.5,99,30),(8.7,104,30)]),8.2,distance=12.)["jenis"],"LEWAT TENGAH")

    def test_the_pass_before_the_shot_is_not_the_shot(self):
        """NED against MAR, minute 88: SIMONS plays it from 24 metres and DEPAY shoots from close."""
        ball = [(0,60,34),(8,79,33),(8.6,87,33),(9.2,94,34),(9.6,99,34)]
        for left in (False,True):
            for name,kind in ((lambda t:5 if t<8.5 else 12,"LEWAT TENGAH"),(None,"TEMBAKAN JAUH")):
                tape = play(ball,plate=name,turned=left)
                self.assertEqual(told(tape,9.2,distance=11.,direction=-1 if left else 1)["jenis"],kind)

    def test_cross_still_on_its_way(self):
        """LEV against INT, minute 58: the goal was counted as a shot in the middle of the cross."""
        tape = play([(0,45,10),(6,87,3),(7,95,9),(7.8,99,30),(8.4,102,34),(10,102,34)])
        for row in range(len(tape.tape)):
            tape.tape[row] = (*tape.tape[row][:4],1,tape.tape[row][5])
        shots = [(107.,"a",float("inf"))]
        story = tape.goal(107.,"a",None,shots,())    # the direction is in doubt again by then
        self.assertEqual((story["jenis"],story["sisi"]),("UMPAN SILANG","kiri"))
        # The same shot is not described a second time, so it stays one shot.
        tape.follow(shots,(),None,112.)
        self.assertEqual(list(tape.done),[(107.,"a")])


    def test_the_line_of_the_defence(self):
        """How high the last four stood three seconds before the shot, and at the shot; the keeper is not one."""
        backs = [lambda t,v=v:(60+4*t,v) for v in (20,30,40,50)]+[stay(103,34)]
        story = told(play([(0,45,34),(9,92,34)],MEN,backs),8.)
        self.assertAlmostEqual(story["garis_bek_3d"],25,delta=1)
        self.assertAlmostEqual(story["garis_bek"],13,delta=1)
        self.assertIsNone(told(play([(0,45,34),(9,92,34)],MEN,backs[2:]),8.)["garis_bek"])

    def test_wrong_sighting_right_before_the_shot(self):
        """LIV against TOT, minute 27: shot from inside the box, but the last ball seen was 13 metres back."""
        tape = play([(0,60,34),(8,88,35),(8.4,88,35)],until=9)
        n = next(i for i,row in enumerate(tape.tape) if row[0]>=108.7)
        tape.tape[n] = (tape.tape[n][0],(78,45),*tape.tape[n][2:])
        self.assertEqual(told(tape,8.8,distance=28.8)["jenis"],"LEWAT TENGAH")
        # A pass back at a normal pace, and then a shot from there, is still one from far out.
        tape = play([(0,60,34),(8,88,35),(8.8,78,40)])
        self.assertEqual(told(tape,8.8,distance=27.6)["jenis"],"TEMBAKAN JAUH")

    def test_the_one_who_crosses_is_not_the_free_shooter(self):
        """LEV against INT: 14 metres of room on the wing, but a crowd where the cross arrived."""
        ball = [(0,45,10),(8,90,8),(9,97,30)]
        winger = lambda t:(45+45*t/8,10-t/4) if t<=8 else (90,8)
        story = told(play(ball,[winger,stay(97,31)],[stay(97,28),stay(96,33),stay(95,36),stay(101,34)]),8.8)
        self.assertEqual(story["jenis"],"UMPAN SILANG")
        self.assertLess(story["ruang"] or 0,3)
        self.assertNotIn("bebas",story_text(story))
        # Halfway through the cross it is no long shot either.
        self.assertNotEqual(told(play(ball),8.4,distance=None)["jenis"],"TEMBAKAN JAUH")
        # Somebody alone in front of the goal is still free.
        story = told(play([(0,45,34),(9,92,34)],[lambda t:(45+47*t/9,34)],[stay(101,34),stay(80,20),stay(80,48),stay(78,34)]),8.8)
        self.assertIn("penembak bebas",story_text(story))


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
