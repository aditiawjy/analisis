import json
import unittest

from duels import Duels
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from player_form import deeds_text, reasons


def play(rows,direction=1):
    """rows: time, touching team or None, ball, defenders of team 1 (x, y); None as a row is a pause. Team 0 attacks x=105."""
    d = Duels()
    for row in rows:
        if row is None:
            d.observe(0.,None,None,(),direction,True)
            continue
        now,touch,ball,men = row
        d.observe(now,touch,ball,[(0,ball[0]-.5,ball[1])]+[(1,*m) for m in men] if ball else (),direction)
    return [(team,how) for _,team,how in d.done],d


def run(speed,seconds,gap=2.,start=70.,since=0.,follow=True):
    """He dribbles at goal; the defender stays gap metres in front of him, or where he was."""
    rows = []
    for i in range(int(seconds*10)+1):
        x = start+speed*i/10
        rows.append((since+i/10,0 if i%2==0 else None,(x,34.),[((x if follow else start)+gap,34.)]))
    return rows


class DuelTests(unittest.TestCase):
    def test_an_attacker_who_gets_no_further_is_stopped(self):
        found,d = play(run(.3,2.5))
        self.assertEqual(found,[(1,"tahan")])
        self.assertEqual(d.stats(10.),{"bek_mematikan_a_laga":0,"bek_mematikan_b_laga":1,"bek_dilewati_a_laga":0,"bek_dilewati_b_laga":0})
        self.assertEqual(d.stats(.5)["bek_mematikan_b_laga"],0)

    def test_an_attacker_who_keeps_coming_is_not(self):
        self.assertEqual(play(run(3.,2.5))[0],[])
        self.assertEqual(play(run(5.,2.5,follow=False))[0],[])      # he ran past him

    def test_a_defender_who_is_beaten(self):
        d = play(run(5.,1.2,follow=False))[1]
        self.assertEqual([team for _,team in d.lost],[1])
        self.assertLess(d.lost[0][0],.5)            # named while he stood there
        self.assertEqual(d.stats(9.)["bek_dilewati_b_laga"],1)
        cover = [(t,k,ball,[*men,(ball[0]+3,34.)]) for t,k,ball,men in run(5.,1.2,follow=False)]
        self.assertEqual(play(cover)[1].lost,[])    # another one is still in front
        far = [(t,k,ball,[men[0] if t<.4 else (men[0][0],50.)]) for t,k,ball,men in run(5.,1.2,follow=False)]
        self.assertEqual(play(far)[1].lost,[])      # nobody was left behind
        self.assertEqual(play(run(5.,1.2,gap=.5,follow=False))[1].lost,[])     # only a glimpse of him

    def test_nobody_in_his_way(self):
        self.assertEqual(play(run(.3,2.5,gap=6.))[0],[])
        self.assertEqual(play(run(.3,2.5,gap=-2.))[0],[])           # the defender is behind him

    def test_far_from_goal_nobody_has_to_be_stopped(self):
        self.assertEqual(play(run(.3,2.5,start=40.))[0],[])

    def test_the_defender_takes_the_ball(self):
        rows = run(1.,.8)
        x = rows[-1][2][0]
        # The one who lost it still stands beside the ball.
        won = [(1.,1,(x,34.),[(x+.5,34.)]),(1.3,1,(x,34.),[(x+.5,34.)])]
        self.assertEqual(play(rows+won)[0],[(1,"rebut")])
        self.assertEqual(play(rows+won[:1]+[(1.2,0,(x,34.),[(x+1,34.)])])[0],[])        # one touch in a duel
        self.assertEqual(play(rows+[None]+won)[0],[])                                    # nothing is joined across a pause

    def test_the_same_man_in_another_shirt_took_nothing(self):
        """BAR - RSO, 48th minute: RSO, white with a blue back, turned round and was read as BAR."""
        d = Duels()
        for now,touch,ball,men in run(1.,.8):
            d.observe(now,touch,ball,[(0,ball[0],34.)]+[(1,*m) for m in men],1)
        for now in (1.,1.1,1.2):
            d.observe(now,1,(70.8,34.),[(1,70.8,34.),(0,80.,34.)],1)
        self.assertEqual(d.done,[])

    def test_a_jump_of_the_map_is_no_pass_back(self):
        """BAR - RSO, 53rd minute: nine metres in a tenth of a second, while he simply dribbled on."""
        rows = run(.5,1.)
        t,_,(x,y),men = rows[-1]
        self.assertEqual(play(rows+[(t+.1,None,(x-9,y),men),(t+.2,0,(x-9,y),men)])[0],[])

    def test_he_has_to_play_it_back(self):
        """MEX - ITA, 72nd minute: met in front of the box by GALLARDO, the ball goes back."""
        for held,back,counted in ((1.,-1,1),(.2,-1,0),(1.,1,0)):        # a mere glimpse, and a pass forward
            rows = run(.5,held)
            t,_,(x,y),men = rows[-1]
            rows += [(t+i/10,None,(x+back*2.5*i,y),men) for i in range(1,5)]
            found,d = play(rows)
            self.assertEqual(found,[(1,"mundur")]*counted)
            if counted:
                self.assertLess(d.done[0][0],t-.3)      # named while he stood there; the plate changes with the pass

    def test_the_other_team_defends_the_other_goal(self):
        d = Duels()
        for i in range(26):
            d.observe(i/10,1 if i%2==0 else None,(30.,34.),[(1,30.5,34.),(0,28.,34.)],1)
        self.assertEqual([row[1:] for row in d.done],[(0,"tahan")])

    def test_an_unknown_direction_tells_nothing(self):
        self.assertEqual(play(run(.3,2.5),None)[0],[])

    def test_one_long_struggle_counts_once(self):
        self.assertEqual(len(play(run(0.,4.))[0]),1)

    def test_a_ball_out_of_sight_ends_it(self):
        rows = run(.3,.8)+[(3.,None,None,())]+run(.3,.8,since=3.1)
        self.assertEqual(play(rows)[0],[])


class NameTests(unittest.TestCase):
    def setUp(self):
        self.p = MatchPatterns()
        self.p.reset(("Merah","Putih"))
        f = self.p.form
        for i in range(60):
            f.observe(i/10,((10,"SILVA"),(23,"GALLARDO")),1,(70.,34.))

    def test_the_defender_on_the_plate_gets_it(self):
        self.p.duels.fresh += [(3.,1),(5.,1)]
        self.p.tell_form(6.)
        did = self.p.form.actions({})
        self.assertEqual([(r["name"],r["mematikan"]) for r in did],[("GALLARDO",2)])
        self.assertEqual(deeds_text(did,{"a":"ITA","b":"MEX"}),"BEK JAGO:  MEX GALLARDO mematikan penyerang 2x")
        self.assertEqual(self.p.players_stats()["pemain_mematikan_b"],"GALLARDO (23) 2")
        next(p for p in self.p.form.players if p["name"][1]=="GALLARDO")["pos"] = "t"       # a midfielder
        self.assertEqual(deeds_text(self.p.form.actions({}),{"a":"ITA","b":"MEX"}),"RAJIN BERTAHAN:  MEX GALLARDO mematikan penyerang 2x")

    def test_being_beaten_lowers_the_mark(self):
        self.p.duels.fresh_lost.append((3.,1))
        self.p.duels.lost.append((3.,1))
        self.p.tell_form(6.)
        row = next(r for r in self.p.form.roster({}) if r["name"]=="GALLARDO")
        self.assertEqual((row["mark"],reasons(row["did"])),(5.7,"1 kali dilewati"))
        self.assertEqual(self.p.players_stats()["pemain_dilewati_b"],"GALLARDO (23) 1")
        again = MatchPatterns()
        restore(again,json.loads(json.dumps(snapshot(self.p))),100.)
        self.assertEqual((again.duels.lost,list(again.form.beaten)),([(103.,1)],[(103.,"b")]))

    def test_stopping_an_attacker_raises_the_mark(self):
        form = self.p.form
        self.p.duels.fresh.append((3.,1))
        self.p.tell_form(6.)
        row = lambda:next(r for r in form.roster({}) if r["name"]=="GALLARDO")
        self.assertEqual((row()["mark"],reasons(row()["did"])),(6.2,"1 hadangan"))
        i = next(iter(form.stops.values()))
        form.losses[4.,"a"] = None,i            # he won the ball with it: that counts already
        self.assertEqual((row()["did"]["hadang"],row()["did"]["rebut"]),(0,1))

    def test_once_is_not_enough_for_the_headline(self):
        self.p.duels.fresh.append((3.,1))
        self.p.tell_form(6.)
        self.assertEqual(deeds_text(self.p.form.actions({}),{"a":"ITA","b":"MEX"}),"")

    def test_it_survives_a_restart(self):
        self.p.form.stopped(3.,1)
        again = MatchPatterns()
        again.form.load(self.p.form.dump(),lambda t:t+100,lambda k:k)
        self.assertEqual([again.form.name(i) for i in again.form.stops.values()],["GALLARDO"])
        self.assertEqual(list(again.form.stops),[(103.,"b")])


if __name__=="__main__":
    unittest.main()
