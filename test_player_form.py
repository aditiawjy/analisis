import json
import unittest
from types import SimpleNamespace as NS

from match_patterns import MatchPatterns
from player_form import KICK, UNREAD, PlayerForm, deeds_list, deeds_text, marks_list, player_text, reasons, sharp_list, standouts


HOME,AWAY = (10,"SILVA"),(9,"KANE")
KEEPER,OTHER = (1,"NAVAS"),(1,"PICKFORD")
PARTNER = (8,"NEVES")


class FormTests(unittest.TestCase):
    """Team a plays from left to right, so its names are on the left plate."""
    def setUp(self):
        self.f = PlayerForm()
        self.now = 0.
        self.shots = []

    def play(self,left,right,seconds,ball=(60.,34.),touch=None,direction=1):
        for _ in range(round(seconds*10)):
            self.f.observe(self.now,(left,right),direction,ball,touch,self.shots)
            self.now = round(self.now+.1,3)

    def away(self,seconds):
        self.play(None,None,seconds,ball=None)

    def shoot(self,holds,then=(4,"MAGUIRE"),shot=True):
        """Silva shoots at Pickford, whose name stays up for so long."""
        self.play(HOME,AWAY,3)
        start = self.now
        if shot:
            self.shots.append((start,"a",15.))
        self.play(HOME,OTHER,holds,ball=(95.,34.))
        if then:
            self.play(HOME,then,1,ball=(90.,30.))
        return start

    def result(self):
        self.assertEqual(len(self.f.saves),1)
        return next(iter(self.f.saves.values()))

    def test_the_keeper_holds_the_ball(self):
        start = self.shoot(2.5)
        self.assertEqual(self.f.saves,{(start,"a"):"ditangkap"})
        self.assertEqual(self.f.name(self.f.shooters[start,"a"]),"SILVA")

    def test_the_keeper_turns_it_away(self):
        self.shoot(.7)
        self.assertEqual(self.result(),"ditepis")

    def test_a_shot_nobody_saw_is_added(self):
        start = self.shoot(2.5,shot=False)
        (t,key,distance),= self.f.extra
        self.assertEqual((t,key),(start,"a"))
        self.assertAlmostEqual(distance,10,delta=.5)
        self.assertEqual(self.result(),"ditangkap")
        # The app now counts it as well; that is no second shot.
        self.shots.append((t,key,distance))
        self.play(HOME,AWAY,1)
        self.assertEqual(len(self.f.extra),1)

    def test_a_back_pass_is_no_shot(self):
        self.play(HOME,AWAY,3,ball=(70.,34.))
        self.play(HOME,OTHER,2.5,ball=(75.,34.))
        self.play(HOME,(4,"MAGUIRE"),1)
        self.assertEqual((self.f.saves,self.f.extra),({},[]))

    def test_a_loose_ball_rolling_to_the_keeper_is_no_shot(self):
        for speed,touch,shots in ((6.,None,0),(20.,None,1),(6.,0,1)):      # rolls, shot, dribbled
            with self.subTest(speed=speed,touch=touch):
                self.setUp()
                self.play(HOME,AWAY,3)
                for k in range(12):         # seen all the way from in front of goal
                    self.play(HOME,AWAY,.1,ball=(98-speed*(1.2-k*.1),37.),touch=touch)
                self.play(HOME,OTHER,2.5,ball=(98.,37.))
                self.assertEqual(len(self.f.extra),shots)

    def test_a_goal_kick_means_the_shot_went_wide(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,AWAY,1)
        self.away(KICK+2)
        self.play(HOME,OTHER,3,ball=(100.,34.))
        self.assertEqual(self.result(),"melenceng")

    def test_a_corner_after_the_keepers_name_is_a_save(self):
        self.shoot(.8,then=None)
        self.away(4)
        self.assertEqual(self.f.saves,{})
        self.f.corner(self.now,"a")
        self.assertEqual(self.result(),"ditepis")

    def test_a_corner_proves_a_save_when_the_ball_was_hidden(self):
        self.play(HOME,AWAY,3,ball=(80.,20.))
        start = self.now
        self.play(HOME,OTHER,.6,ball=None)
        self.away(10)
        self.assertEqual((self.f.saves,self.f.extra),({},[]))
        self.f.corner(self.now,"b")             # the other team's corner proves nothing
        self.assertEqual(self.f.extra,[])
        self.f.corner(self.now,"a")
        self.assertEqual(self.f.saves,{(start,"a"):"ditepis"})
        self.assertAlmostEqual(self.f.extra[0][2],28.7,delta=.1)
        self.assertEqual(self.f.name(self.f.shooters[start,"a"]),"SILVA")

    def test_a_goal_kick_proves_a_wide_shot_when_the_ball_was_hidden(self):
        self.play(HOME,AWAY,3,ball=(80.,20.))
        start = self.now
        self.play(HOME,OTHER,.6,ball=None)
        self.away(10)
        self.play(HOME,OTHER,1,ball=(100.,34.))
        self.assertEqual(self.f.saves,{(start,"a"):"melenceng"})
        self.assertEqual(len(self.f.extra),1)

    def test_a_free_kick_by_the_keeper_is_no_goal_kick(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,AWAY,1)
        self.away(KICK+2)
        self.play(HOME,OTHER,3,ball=(85.,34.))
        self.assertEqual(self.f.saves,{})

    def stall(self,seconds):
        """The video stands still; after 1.5 s the app calls that a pause."""
        for k in range(round(seconds*10)):
            self.f.observe(self.now,(None,None),None,shots=self.shots,stop=k>=15,frozen=True)
            self.now = round(self.now+.1,3)

    def test_a_stalled_video_is_no_goal_kick(self):
        """NED-GER 33:09: four seconds of standing video in front of goal made Kimmich a keeper."""
        for seconds in (1.2,4,30):
            self.setUp()
            self.play(HOME,AWAY,3)
            self.shots.append((self.now,"a",15.))
            self.play(HOME,AWAY,1)
            self.stall(seconds)
            self.play(HOME,AWAY,1,ball=(99.,34.))
            self.assertEqual((self.f.saves,self.f.goal_kicks),({},set()))
            self.f.corner(self.now,"a")             # what comes next still tells
            self.assertEqual(self.result(),"mental")

    def test_a_break_is_seen_although_the_video_stalls_in_it(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,AWAY,1)
        self.away(2)
        self.stall(3)
        self.away(2)
        self.play(HOME,OTHER,3,ball=(100.,34.))
        self.assertEqual(self.result(),"melenceng")

    def test_a_stall_makes_no_save_longer(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,OTHER,.4,ball=(95.,34.))
        self.stall(1.4)
        self.play(HOME,OTHER,.3,ball=(97.,34.))
        self.play(HOME,(4,"MAGUIRE"),1,ball=(90.,30.))
        self.assertEqual(self.result(),"ditepis")

    def test_the_first_save_counts_once_it_is_clear_who_the_keeper_is(self):
        keeper = 12,"MEIER"
        self.play(HOME,AWAY,3)
        start = self.now
        self.shots.append((start,"a",15.))
        self.play(HOME,keeper,.8,ball=(97.,34.))
        self.play(HOME,(4,"MAGUIRE"),2,ball=(92.,20.))
        self.away(6)
        self.f.corner(self.now,"a")
        self.assertEqual(self.f.saves,{(start,"a"):"mental"})
        self.play(HOME,(4,"MAGUIRE"),5)
        self.away(KICK+3)
        self.play(HOME,keeper,2,ball=(100.,34.))         # his goal kick
        self.assertEqual(self.f.saves,{(start,"a"):"ditepis"})

    def test_a_shot_is_counted_once_it_is_clear_who_the_keeper_is(self):
        """MEX-ARG, 65:55: a header was saved by a keeper with number 23, ten minutes before his first goal kick."""
        keeper = 12,"MEIER"
        starts = []
        for holds,ball in ((.8,(97.,34.)),(2.5,(97.,30.)),(2.5,(97.,60.))):     # saved, caught, and picked up at the side
            self.play(HOME,(4,"MAGUIRE"),3)
            starts.append(self.now)
            self.play(HOME,keeper,holds,ball=ball)
            self.play(HOME,(4,"MAGUIRE"),8)
        self.assertEqual((self.f.extra,self.f.saves),([],{}))
        self.away(KICK+3)
        self.play(HOME,keeper,2,ball=(100.,34.))         # his goal kick
        self.assertEqual(self.f.saves,{(starts[0],"a"):"ditepis",(starts[1],"a"):"ditangkap"})
        self.assertEqual([(t,key) for t,key,_ in self.f.extra],[(t,"a") for t in starts[:2]])
        self.assertEqual({self.f.name(i) for i in self.f.shooters.values()},{"SILVA"})

    def test_a_defender_named_in_front_of_goal_saves_nothing(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,(5,"MEPHAM"),.8,ball=(97.,34.))
        self.play(HOME,(4,"MAGUIRE"),5,ball=(92.,20.))
        self.play(HOME,(5,"MEPHAM"),3)
        self.assertEqual(self.f.saves,{})

    def test_a_name_somewhat_like_a_known_keeper_is_no_keeper(self):
        self.assertFalse(self.f.is_keeper(self.f.index((23,"JASON"),0)))
        self.assertTrue(self.f.is_keeper(self.f.index((23,"SIMQN"),1)))

    def test_a_glimpse_of_the_keeper_long_before_a_corner_is_no_save(self):
        self.play(HOME,AWAY,3,ball=(80.,20.))
        self.play(HOME,OTHER,.2,ball=None)
        self.play(HOME,(4,"MAGUIRE"),8,ball=(70.,20.))
        self.away(5)
        self.f.corner(self.now,"a")
        self.assertEqual((self.f.saves,self.f.extra),({},[]))

    def test_a_corner_without_the_keeper_was_blocked(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,AWAY,1)
        self.away(4)
        self.f.corner(self.now,"a")
        self.assertEqual(self.result(),"mental")

    def test_a_corner_after_more_play_belongs_to_something_else(self):
        self.play(HOME,AWAY,3)
        self.shots.append((self.now,"a",15.))
        self.play(HOME,AWAY,14)
        self.away(4)
        self.f.corner(self.now,"a")
        self.assertEqual(self.f.saves,{})

    def test_a_corner_long_after_the_shot_says_nothing(self):
        self.shoot(.8,then=None)
        self.away(70)
        self.f.corner(self.now,"a")
        self.assertEqual(self.f.saves,{})

    def test_a_shot_noticed_later_still_gets_its_result(self):
        self.play(HOME,AWAY,3)
        self.play(HOME,OTHER,.2,ball=(95.,34.))
        self.play(HOME,(4,"MAGUIRE"),.5)
        self.assertEqual(self.f.saves,{})
        self.shots.append((self.now-1,"a",15.))
        self.play(HOME,(4,"MAGUIRE"),.5)
        self.assertEqual(self.result(),"ditepis")

    def test_a_name_that_is_not_read_yet_is_no_break(self):
        """The first time the keeper is shown his name takes half a second to read."""
        self.play(HOME,AWAY,3)
        start = self.now
        self.play(HOME,UNREAD,.6,ball=(95.,34.))
        self.play(HOME,OTHER,1.6,ball=None)
        self.play(HOME,(4,"MAGUIRE"),1)
        self.assertEqual(self.f.saves,{(start,"a"):"ditangkap"})

    def test_a_keeper_with_another_number_is_found(self):
        for k in range(4):
            self.assertFalse(self.f.is_keeper(self.f.index((77,"MEIER"),1)))   # a defender is shown there once or twice
            self.play(HOME,(77,"MEIER"),1,ball=(99.,34.))
            self.play(HOME,AWAY,2)
        i = self.f.index((77,"MEIER"),1)
        self.assertTrue(self.f.is_keeper(i))
        self.assertFalse(self.f.is_keeper(self.f.index(AWAY,1)))

    def test_the_squads_change_places_at_half_time(self):
        self.play(HOME,AWAY,3)
        self.assertEqual((self.f.direction(),self.f.left),(1,0))
        self.away(20)
        self.play(AWAY,HOME,2,direction=-1)
        self.assertEqual((self.f.direction(),self.f.left),(-1,1))
        self.assertEqual(len(self.f.players),2)
        self.assertEqual(self.f.key(self.f.players[0]["squad"]),"a")

    def test_passes_and_lost_balls(self):
        self.play(HOME,AWAY,1,touch=0)
        self.play((8,"NEVES"),AWAY,1,touch=0)
        self.play((8,"NEVES"),AWAY,.1,touch=1)      # one touch in a duel
        self.play((8,"NEVES"),AWAY,1,touch=0)
        silva,kane,neves = self.f.players
        self.assertEqual((silva["operan"],neves["hilang"],kane["rebut"]),(1,0,0))
        self.play((8,"NEVES"),AWAY,1,touch=1)
        self.assertEqual((neves["hilang"],kane["rebut"]),(1,1))

    def test_marks_tell_who_does_well(self):
        start = self.shoot(2.5)
        for i,p in enumerate(self.f.players):
            p["sentuhan"] = 20
        self.f.players[self.f.index(AWAY,1)]["hilang"] = 4
        rows = self.f.marks({(start,"a"):"gol",(start+9,"a"):"ditangkap"})
        best,poor = standouts(rows)["a"][0],standouts(rows)["b"][1]
        self.assertEqual([player_text(r) for r in best],["SILVA 7,3 (1 gol)"])
        self.assertEqual([player_text(r) for r in poor],["KANE 5,0 (4 kehilangan bola)"])

    def test_everybody_who_played_is_listed(self):
        start = self.shoot(2.5)
        silva,kane = (self.f.players[self.f.index(name,i)] for i,name in enumerate((HOME,AWAY)))
        silva["sentuhan"],kane["sentuhan"],kane["operan"] = 20,3,2
        self.f.index((10,"S1 4F"),0)                                # Silva read wrong
        self.f.players[-1]["times"] = 3
        self.f.index((14,"XQ"),0)                                   # read once, never on the ball
        results = {(start,"a"):"gol"}
        rows = self.f.roster(results)
        self.assertEqual([(r["name"],r["number"],r["mark"],r["keeper"]) for r in rows if r["name"] in ("SILVA","KANE","S1 4F","XQ")],
                         [("SILVA",10,7.3,False),("KANE",9,None,False)])
        self.assertEqual((marks_list(rows,"a"),marks_list(rows,"b")),("SILVA (10) 7,3",""))
        self.assertEqual(reasons(rows[0]["did"]),"1 gol")
        self.assertEqual(len(self.f.marks(results)),sum(r["mark"] is not None for r in rows))

    def test_who_shoots_and_whose_passes_are_cut_off(self):
        """The plate names the receiver as soon as the ball is kicked."""
        self.play(HOME,AWAY,2)
        self.play((8,"NEVES"),AWAY,1)
        self.f.cut(3.,1,2.1)                # Silva's pass to Neves, taken by Kane
        self.assertEqual([self.f.name(i) for i in self.f.cuts[3.,"b"]],["SILVA","KANE"])
        self.f.shooters.update({(5.,"a"):0,(6.,"a"):0,(7.,"a"):0})
        rows = self.f.actions({(5.,"a"):"gol",(6.,"a"):"ditepis",(7.,"a"):"melenceng"})
        self.assertEqual(rows[0],dict(team="a",name="SILVA",number=10,tembakan=3,tepat=2,gol=1,dipotong=1,memotong=0))
        self.assertEqual(deeds_text(rows,{"a":"NED","b":"ENG"}),"PENYERANG TAJAM:  NED SILVA 3 tembakan, 2 tepat, 1 gol")
        self.assertEqual((deeds_list(rows,"a","dipotong"),deeds_list(rows,"b","memotong")),("SILVA (10) 1","KANE (9) 1"))
        kept = json.loads(json.dumps(self.f.dump()))
        again = PlayerForm()
        again.load(kept,lambda t:t+100,lambda k:k)
        self.assertEqual([again.name(i) for i in again.cuts[103.,"b"]],["SILVA","KANE"])

    def test_the_keeper_or_a_break_names_no_passer(self):
        self.play(KEEPER,AWAY,2)
        self.f.cut(3.,1,1.9)
        self.assertEqual(self.f.cuts[3.,"b"][0],None)
        self.play(HOME,AWAY,1)
        self.away(4)
        self.f.cut(6.8,1,6.)
        self.assertNotIn((6.8,"b"),self.f.cuts)

    def test_the_sharp_one_has_hit_the_target_twice(self):
        """ESP - MEX 2-2: Gimenez scored with both shots, Morata shot five times without a goal."""
        row = lambda team,name,shots,aimed,goals:dict(team=team,name=name,number=9,tembakan=shots,tepat=aimed,gol=goals,dipotong=0,memotong=0)
        rows = [row("a","MORATA",5,4,0),row("a","RODRI",1,1,1),row("b","ANTUNA",3,2,0),row("b","GIMENEZ",2,2,2)]
        names = dict(a="ESP",b="MEX")
        text = deeds_text(rows,names).split("\n")
        self.assertEqual(text,["PENYERANG TAJAM:  ESP MORATA 5 tembakan, 4 tepat, 0 gol   |   MEX GIMENEZ 2 tembakan, 2 tepat, 2 gol",
                               "SERING MENEMBAK:  MEX ANTUNA 3x (2 tepat)"])
        self.assertEqual(sharp_list(rows,"b"),"GIMENEZ (9) 2 tembakan, 2 tepat, 2 gol")
        self.assertEqual(deeds_text([row("a","SAKA",3,1,1)],names),"SERING MENEMBAK:  ESP SAKA 3x (1 tepat)")
        self.assertEqual(sharp_list([],"a"),"")

    def test_a_plate_not_read_yet_is_not_the_player_before(self):
        def play(left,plate,seconds):
            for _ in range(round(seconds*10)):
                self.f.observe(self.now,(left,AWAY),1,(60.,34.),plates=(plate,9))
                self.now += .1
        self.now = 0.
        play(HOME,1,2)
        play(UNREAD,2,1)
        self.assertFalse(self.f.shot_by(2.5,"a"))
        self.f.nameless.append((2.5,self.f.shot_by,(2.5,"a")))
        play(PARTNER,2,.2)                                # now it was read
        self.assertEqual(self.f.name(self.f.shooters[2.5,"a"]),PARTNER[1])
        play(UNREAD,3,1)
        self.f.nameless.append((3.8,self.f.shot_by,(3.8,"a")))
        play(HOME,1,.5)                                 # gone before it was read, so nobody knows who it was
        self.assertNotIn((3.8,"a"),self.f.shooters)
        self.assertEqual(len(self.f.nameless),1)
        play(HOME,1,95)
        self.assertEqual(self.f.nameless,[])

    def test_a_rival_with_nearly_the_same_name_does_not_turn_the_squads(self):
        """TOT - LIV: H. KANE 10 against S. MANE 10."""
        for _ in range(3):
            self.play((11,"E. LAMELA"),(10,"S. MANE"),1)
            self.play((10,"H. KANE"),None,2)
        self.assertEqual(self.f.left,0)
        self.assertEqual([(self.f.name(i),p["squad"]) for i,p in enumerate(self.f.players)],
                         [("E. LAMELA",0),("S. MANE",1),("H. KANE",0)])

    def test_a_player_hardly_seen_gets_no_mark(self):
        self.play(HOME,AWAY,1,touch=0)
        self.f.players[0]["sentuhan"] = 3
        self.assertEqual(self.f.marks({}),[])

    def test_nothing_is_said_while_the_teams_are_unknown(self):
        self.play(HOME,AWAY,3,direction=None)
        self.play(HOME,OTHER,2.5,ball=(95.,34.),direction=None)
        self.assertEqual((self.f.saves,self.f.extra,self.f.marks({})),({},[],[]))

    def test_it_goes_on_after_a_restart(self):
        start = self.shoot(2.5)
        saved = json.loads(json.dumps(self.f.dump(),default=float))
        for swapped in (False,True):
            new = PlayerForm()
            for k in range(20):        # half-time has passed: the squads stand on the other side
                new.observe(k*.1,(AWAY,HOME),1 if swapped else -1,(50.,34.),None,[])
            key = lambda k:{"a":"b","b":"a"}[k] if swapped else k
            new.load(saved,lambda t:t-100,key)
            i = new.shooters[start-100,key("a")]
            self.assertEqual((new.name(i),new.key(new.players[i]["squad"])),("SILVA",key("a")))
            self.assertEqual(len(new.players),4)
            self.assertEqual(new.left,0)
        empty = PlayerForm()
        empty.load(saved,lambda t:t,lambda k:k)
        self.assertEqual((empty.left,empty.direction(),len(empty.players)),(0,1,4))


class MatchTests(unittest.TestCase):
    """The names inside the whole analysis, with the video and the ball replaced."""
    def setUp(self):
        self.p = p = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.enable_names("tesseract",None)
        p.tracker.orientation.manual = True
        p.tracker.direction = 1
        self.up = [HOME,AWAY]
        p.plates = NS(observe=lambda rgb:[None if name is None else i for i,name in enumerate(self.up)],
                      poll=lambda worker:None,name=lambda side,i,_=False:self.up[side])
        self.now = 0.

    def play(self,seconds,x=60.,touch=0,stop=False,**up):
        for side,name in up.items():
            self.up["left right".split().index(side)] = name
        for _ in range(round(seconds*5)):
            self.p.possession.history.append(NS(seen=x is not None,absolute=x,lateral=34.,owner=-1))
            self.p.shots.observe(self.now,None,None,1 if self.p.tracker.orientation.manual else None)
            self.p.results.observe(self.now,None,False,self.p.shots.done,1)
            self.p.follow_plates(None,touch,self.now,stop)
            self.now = round(self.now+.2,3)

    def test_a_shot_only_the_names_show_is_counted_with_its_result(self):
        self.play(3)
        self.play(2.4,x=95.,right=OTHER)
        self.play(1,right=(4,"MAGUIRE"))
        (t,key,_),= self.p.shots.done
        self.assertEqual((key,self.p.results.results[t,key]),("a","ditangkap"))
        stats = self.p.results.stats(self.now,self.p.shots.done)
        self.assertEqual((stats["tembakan_tepat_a_laga"],stats["tembakan_ditangkap_a_laga"]),(1,1))
        self.play(12)
        self.assertEqual(self.p.results.results[t,key],"ditangkap")     # the ball itself showed nothing

    def test_the_result_waits_for_the_direction(self):
        self.p.tracker.orientation.manual = False
        self.play(3)
        self.play(2.4,x=95.,right=OTHER)
        self.play(1,right=(4,"MAGUIRE"))
        self.assertEqual((self.p.shots.done,self.p.results.results),([],{}))
        self.p.tracker.orientation.manual = True
        self.play(1)
        (t,key,_),= self.p.shots.done
        self.assertEqual(self.p.results.results[t,key],"ditangkap")

    def test_a_goal_on_the_board_beats_the_names(self):
        self.play(3)
        self.play(.6,x=95.,right=OTHER)
        self.play(1,right=(4,"MAGUIRE"))
        (t,key,_),= self.p.shots.done
        self.p.results.scored(self.now,"a",self.p.shots.done,self.now)
        self.p.results.from_plate((t,key),"ditepis",self.now)
        self.assertEqual(self.p.results.results[t,key],"gol")

    def test_players_in_form_reach_the_log(self):
        self.play(3)
        for t in (1.,2.):
            self.p.shots.done.append((t,"a",12.))
            self.p.form.shooters[t,"a"] = 0
            self.p.results.results[t,"a"] = "gol"
        row = self.p.players_stats()
        self.assertEqual(row["pemain_bagus_a"],"SILVA 8,6 (2 gol)")
        self.assertEqual(row["pemain_kurang_b"],"")
        self.assertEqual((row["pemain_tembakan_a"],row["pemain_dipotong_a"]),("SILVA (10) 2",""))
        self.p.cuts.fresh.append((self.now,1,1.))
        self.play(1)
        self.assertEqual(self.p.players_stats()["pemain_dipotong_a"],"SILVA (10) 1")

    def test_a_video_that_stands_still_is_no_goal_kick(self):
        self.play(3)
        for hidden in (False,True):
            for _ in range(25):
                if hidden:
                    self.p.observe_blocked(self.now)
                else:
                    self.p.follow_plates(None,None,self.now,True,True)
                self.now = round(self.now+.2,3)
            self.play(1,x=99.)
            self.assertEqual(self.p.form.goal_kicks,set())
        self.play(5,stop=True)
        self.play(1,x=99.)
        self.assertEqual(len(self.p.form.goal_kicks),1)

    def test_a_name_that_is_read_late_still_counts(self):
        """The keeper is named for .6 s, and his name is read a second after that."""
        self.play(3)
        start = self.now
        late = {0:HOME,1:AWAY,2:OTHER,3:(4,"MAGUIRE")}
        shown,read = [0,1],{0,1}
        self.p.plates.observe = lambda rgb:shown
        self.p.plates.name = lambda side,i,_:late[i] if i in read else None
        shown[1] = 2
        self.play(.6,x=95.)
        shown = [0,3]
        self.play(1)
        self.assertEqual(self.p.shots.done,[])
        read |= {2,3}
        self.play(.2)
        self.assertEqual([(round(t,1),key) for t,key,_ in self.p.shots.done],[(start,"a")])
        self.assertEqual(self.p.results.results[self.p.shots.done[0][:2]],"ditepis")
        self.assertEqual(len(self.p.unnamed),0)

    def test_a_name_nobody_can_read_does_not_hold_up_the_rest(self):
        self.play(3)
        self.p.plates.name = lambda side,i,_:None
        self.play(8)
        self.assertLess(len(self.p.unnamed),17)

    def test_without_names_the_rest_goes_on(self):
        self.p.reader = None
        self.play(3)
        self.assertEqual((self.p.form.players,self.p.shots.done),([],[]))


if __name__ == "__main__":
    unittest.main()
