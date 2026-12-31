import json
import unittest

from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from missed_cuts import MissedCuts
from player_form import deeds_list, player_text, reasons


def go_by(missed,start=0.,beside=1.,length=16.,seconds=1.,taker=0,x=80.,way=1,where=.5,bend=0.,after=2):
    """Team 0 passes from x along the pitch; a defender stands `beside` metres from the line, at `where` of the way."""
    steps = round(seconds*10)
    turn = lambda u:u if way==1 else 105-u
    ends = (0,turn(x),34.),(0,turn(x+length),34.)
    man = (1,turn(x+length*where),34.+beside)
    missed.observe(start,0,(turn(x),34.),[*ends,man],way)
    for i in range(1,steps):
        ball = turn(x+length*i/steps),34.+(bend if i==steps//2 else 0.)
        missed.observe(start+i/10,None,ball,[*ends,man],way)
    for i in range(after):
        missed.observe(start+seconds+i/10,taker,(turn(x+length),34.),[*ends,man],way)


class MissedCutTests(unittest.TestCase):
    def test_a_pass_that_goes_by_a_defender_within_reach(self):
        for way in (1,-1):
            missed = MissedCuts()
            go_by(missed,way=way)
            self.assertEqual([team for _,team in missed.done],[1])
            self.assertAlmostEqual(missed.done[0][0],.5)
        self.assertEqual(missed.stats(9.),{"gagal_potong_a_laga":0,"gagal_potong_b_laga":1})

    def test_what_is_no_failure(self):
        for name,new in dict(terlalu_jauh=dict(beside=4.),berhasil_dipotong=dict(taker=1),umpan_panjang=dict(length=30.,x=70.,seconds=1.5),
                             digiring=dict(seconds=2.9),di_daerah_penyerang=dict(x=15.),menempel_pengoper=dict(where=.05),
                             bola_berbelok=dict(bend=5.),satu_sentuhan=dict(after=1)).items():
            with self.subTest(name):
                missed = MissedCuts()
                go_by(missed,**new)
                self.assertEqual(missed.done,[])

    def test_a_pause_in_between(self):
        missed = MissedCuts()
        missed.observe(0.,0,(80.,34.),[(0,80.,34.)],1)
        missed.observe(.1,None,None,[],1,True)
        self.assertIsNone(missed.left)


class MarkTests(unittest.TestCase):
    def setUp(self):
        self.p = MatchPatterns()
        self.p.reset(("Merah","Putih"))
        form = self.f = self.p.form
        form.votes = [[300,0],[0,300]]
        self.back = form.index((4,"VAN DIJK"),1)
        form.players[self.back]["sentuhan"] = 20
        form.changes.append((0.,1,self.back))

    def mark(self):
        return self.f.marks({})[0]

    def test_often_failing_lowers_the_mark(self):
        self.assertEqual(self.mark()[0],6.)
        self.assertTrue(self.f.missed_by(5.,1))
        self.assertEqual(self.mark()[0],6.)         # once is not often
        self.f.missed_by(15.,1)
        self.assertEqual(self.mark()[0],5.6)
        self.f.missed_by(25.,1)
        self.assertEqual(player_text(self.mark()),"VAN DIJK 5,4 (3 gagal memotong operan)")
        self.assertEqual(deeds_list(self.f.actions({}),"b","gagal"),"VAN DIJK (4) 3")

    def test_goals_against_lower_the_mark_of_a_defender(self):
        """LIV - ATA 1-4, 31 December 2026: V. VAN DIJK still had 6,5 and FABINHO 6,7."""
        striker = self.f.index((9,"R. FIRMINO"),1)
        self.f.players[striker]["sentuhan"] = 20
        self.f.changes.clear()
        self.f.changes.append((8.,1,self.back))
        goals = {(10.,"a"):"gol",(200.,"a"):"gol",(300.,"b"):"gol",(400.,"a"):"ditepis"}
        self.f.conceded(16.,goals)
        self.assertEqual(self.f.marking,{(10.,"a"):self.back})      # the others are too long ago or not known yet
        marks = {name:(mark,did) for mark,_,name,did in self.f.marks(goals)}
        self.assertEqual((marks["VAN DIJK"][0],marks["R. FIRMINO"][0]),(5.1,6.))     # two goals, one of them beside him
        self.assertEqual((marks["VAN DIJK"][1]["jebol"],marks["VAN DIJK"][1]["lepas"]),(2,1))
        self.assertEqual(reasons(marks["VAN DIJK"][1]),"2 kebobolan, 1 gol di dekatnya")
        new = MatchPatterns()
        restore(new,json.loads(json.dumps(snapshot(self.p))),100.)
        self.assertEqual(new.form.marking,{(110.,"b" if new.form.key(1)=="a" else "a"):0})

    def test_where_everybody_plays(self):
        from name_plates import listed
        from player_form import POSITIONS, position_text, positions
        lines = [line for line in POSITIONS.read_text(encoding="utf-8").splitlines() if line and line[0] not in "#["]
        self.assertEqual({line.partition(" ")[2] if line.partition(" ")[0].isdigit() else line for line in lines}-listed(),set())
        self.assertEqual(len(lines),len(set(lines)))        # nobody has two
        self.assertEqual(positions()["MILENKOVIC"],"b")     # as EA writes N. MILENKOVIC
        self.assertNotIn("MARTINEZ",positions())            # there are keepers, defenders and strikers of that name
        def told(number,name,up=0,own=0):
            i = self.f.index((number,name),0)
            self.f.players[i].update(naik=up,jaga=own)
            return position_text(dict(position=self.f.position(i)))
        # ARG - MEX, 31 December 2026: the number tells which of the two it is.
        self.assertEqual((told(9,"ALVAREZ"),told(4,"ALVAREZ"),told(23,"MARTINEZ"),told(22,"MARTINEZ")),("(d)","(t)","(K)","(d)"))
        self.assertNotIn("ALVAREZ",positions())
        self.assertEqual(told(1,"DIBUSZ"),"(K)")            # listed with and without his initial
        self.assertEqual(told(26,"A. ROBERTSON",9),"(b)")   # known, although he is mostly seen up front
        self.assertEqual(told(14,"J. HENDERSON",3,5),"(t)")
        self.assertEqual(told(9,"H. KANE"),"(d)")
        self.assertEqual(told(95,"P. GOLLINI"),"(K)")       # before his first goal kick
        self.assertEqual(told(1,"D. ZAPATA"),"(d)")         # 91 read as 1
        for number,up,own,text in ((55,3,0,"(d?)"),(56,4,1,"(d?)"),(57,0,4,"(b?)"),(61,1,6,"(t?)"),(58,3,3,"(t?)"),(59,1,1,""),(60,0,0,"")):
            self.assertEqual(told(number,"QWERTZUIOPASDF"[:number-50],up,own),text)

    def test_a_goal_told_after_a_restart_still_has_its_defender(self):
        self.f.last = 12.
        new = MatchPatterns()
        restore(new,json.loads(json.dumps(snapshot(self.p))),100.)
        key = "a" if new.form.squad("a")!=new.form.players[0]["squad"] else "b"
        new.form.conceded(150.,{(110.,key):"gol",(130.,key):"gol"})
        self.assertEqual(new.form.marking,{(110.,key):0})       # nobody watched at the second

    def test_playing_somewhere_else_today(self):
        def told(number,name,up,own,sides=()):
            i = self.f.index((number,name),0)
            self.f.players[i].update(naik=up,jaga=own,sisi=list(sides))
            return self.f.position(i)
        told(8,"J. HENDERSON",6,10)
        self.assertEqual(told(9,"H. KANE",0,5),("b",False))
        self.assertEqual(told(9,"H. KANE",1,5),("d",True))
        self.assertEqual(told(9,"H. KANE",0,1),("d",True))
        self.assertEqual(told(26,"A. ROBERTSON",6,0),("d",False))
        self.assertEqual(told(26,"A. ROBERTSON",6,1),("b",True))
        self.assertEqual(told(14,"D. RICE",0,9),("t",True))         # in front of the defence is no centre-back
        self.assertEqual(told(55,"QWERT",5,4,(25.,28.,3.,22.)),("b",False))      # up and back along the flank
        self.assertEqual(told(55,"QWERT",5,4,(2.,8.,20.,10.)),("t",False))

    def test_a_goal_nobody_saw_counts_against_the_defenders(self):
        """CRO - ENG, 31 December 2026: 2-2 while the program was closed; the board tells it."""
        keeper = self.f.index((1,"ALISSON"),1)
        self.f.players[keeper]["sentuhan"] = 20
        self.f.score = dict(a=2,b=3)
        did = {name:did for _,_,name,did in self.f.marks({(10.,"a"):"gol"})}
        self.assertEqual((did["VAN DIJK"]["jebol"],did["ALISSON"]["kebobolan"]),(2,2))
        self.f.follow_board((3,2),-1)               # came on screen like this: nobody seen since is to blame
        self.f.follow_board((3,3),-1)
        did = {name:did for _,_,name,did in self.f.marks({(10.,"a"):"gol"})}
        self.assertEqual((did["VAN DIJK"]["jebol"],did["ALISSON"]["kebobolan"]),(1,1))
        self.f.follow_board((0,1),-1)               # that was the score of the match before
        self.f.follow_board((0,2),-1)
        did = {name:did for _,_,name,did in self.f.marks({(10.,"a"):"gol"})}
        self.assertEqual((self.f.began,did["VAN DIJK"]["jebol"]),((0,1),1))
        self.f.score = None
        did = {name:did for _,_,name,did in self.f.marks({(10.,"a"):"gol"})}
        self.assertEqual((did["VAN DIJK"]["jebol"],did["ALISSON"]["kebobolan"]),(1,1))

    def test_a_midfielder_in_the_centre_of_the_defence(self):
        i = self.f.index((14,"D. RICE"),0)
        p = self.f.players[i]
        p["tempat"] = [10.,12.,15.,9.,30.,40.,50.]
        self.assertEqual(self.f.position(i),("t",True))         # too little seen
        p["tempat"].append(35.)
        self.assertEqual(self.f.position(i),("b",False))
        p["naik"] = 1
        self.assertEqual(self.f.position(i),("t",True))
        p.update(naik=0,tempat=[10.,12.,25.,29.,30.,40.,50.,60.])
        self.assertEqual(self.f.position(i),("t",True))

    def test_the_user_moves_a_player(self):
        i = self.f.index((14,"D. RICE"),0)
        self.f.move(i)
        self.assertEqual(self.f.position(i),("b",True))
        new = MatchPatterns()
        restore(new,json.loads(json.dumps(snapshot(self.p))),100.)
        self.assertEqual(new.form.position(i),("b",True))
        for letter in ("t","d","t"):                # the last is from the list again
            self.f.move(i)
            self.assertEqual(self.f.position(i),(letter,True))
        self.assertIsNone(self.f.players[i]["pos"])

    def test_the_keeper_is_not_blamed(self):
        keeper = self.f.index((1,"ALISSON"),1)
        self.f.changes.append((3.,1,keeper))
        self.assertFalse(self.f.missed_by(5.,1))

    def test_kept_after_a_restart_and_older_files_still_open(self):
        self.p.missed.done += [(5.,1),(15.,1)]
        for t in (5.,15.):
            self.f.missed_by(t,1)
        data = json.loads(json.dumps(snapshot(self.p)))
        new = MatchPatterns()
        restore(new,data,100.)
        self.assertEqual(new.missed.done,[(105.,1),(115.,1)])
        self.assertEqual(new.form.marks({})[0][0],5.6)
        del data["missed"],data["form"]["missed"]
        for player in data["form"]["players"]:
            del player["gagal"]
        old = MatchPatterns()
        restore(old,data,100.)
        self.assertEqual(old.form.marks({})[0][0],6.)

    def test_two_readings_of_one_man_are_added(self):
        self.f.missed_by(5.,1)
        other = self.f.index((4,"XQZW"),1)
        self.f.missed[15.,"b"] = other
        self.f.join(self.back,other)
        self.assertEqual(set(self.f.missed.values()),{self.back})


if __name__=="__main__":
    unittest.main()
