import json
import unittest

from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from missed_cuts import MissedCuts
from player_form import deeds_list, player_text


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
