import json
import unittest
from types import SimpleNamespace as NS

from match_patterns import MatchPatterns
from player_form import KICK, WORTH, worth, SURE, UNREAD, PlayerForm, deeds_list, deeds_text, marks_list, player_text, reasons, sharp_list, standouts, squads_text, lately_list, lately_text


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

    def unseen_goal(self,ball,then=None,corner=None):
        """Silva takes the ball into the box, then nothing is seen until the board shows a goal."""
        self.play(HOME,AWAY,3)
        moment = self.now
        self.play(HOME,AWAY,2,ball=ball)
        self.away(4)
        if then:
            self.play(then,AWAY,1,ball=None)
        self.away(4)
        if corner:
            self.f.corner(moment-4,corner)
        self.f.unseen_goals[moment,"a"] = self.now
        self.shots.append((moment,"a",float("inf")))
        self.away(1)
        self.play(PARTNER,AWAY,3)           # the next kick-off says nothing about it
        return self.f.shooters.get((moment,"a"))

    def test_scorer_of_a_goal_whose_shot_was_not_seen(self):
        self.assertEqual(self.f.name(self.unseen_goal((95.,36.))),"SILVA")

    def test_who_went_to_the_wing_is_not_the_scorer(self):
        """ARS - UDI, 30 December 2026: LASAGNA got the goal of DE PAUL."""
        self.assertIsNone(self.unseen_goal((93.,63.)))
        self.assertEqual(sum(r["gol"] for r in self.f.actions({s[:2]:"gol" for s in self.shots})),0)

    def test_goal_from_a_corner(self):
        """BEL - SWE, 30 December 2026, 40:51: ISAK got it because his name was still up."""
        self.assertIsNone(self.unseen_goal((95.,36.),corner="a"))

    def test_a_corner_of_the_other_team_says_nothing(self):
        self.assertEqual(self.f.name(self.unseen_goal((95.,36.),corner="b")),"SILVA")

    def test_another_one_named_after_the_break(self):
        self.assertIsNone(self.unseen_goal((95.,36.),then=PARTNER))

    def test_the_other_goal_is_far_away(self):
        self.assertIsNone(self.unseen_goal((10.,34.)))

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

    def test_a_spot_in_front_of_goal_while_the_ball_is_beside_it(self):
        """MEX - SCO, 69:01: OCHOA picked up a ball his own defender had cleared."""
        for place,shots in ((58.,0),(37.,1)):
            self.setUp()
            self.play(HOME,AWAY,3)
            self.play(HOME,AWAY,.1,ball=(100.,31.))
            self.play(HOME,AWAY,.4,ball=(102.,place))
            self.play(HOME,OTHER,2.5,ball=(102.,place))
            self.assertEqual(len(self.f.extra),shots)

    def test_a_long_ball_back_to_the_keeper_is_no_shot(self):
        """TOR - RSO, 73:31; but SWE - GER, 1904: lost close to his own goal, a rival shot at once."""
        for start,shots in ((77.,0),(98.,1)):
            self.setUp()
            self.play(HOME,AWAY,3)
            self.play(HOME,AWAY,.8,ball=(start,50.),touch=1)
            self.play(HOME,AWAY,.6,ball=None)
            self.play(HOME,AWAY,.3,ball=(94.,34.))
            self.play(HOME,OTHER,2.5,ball=(97.,34.))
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

    def test_opened_right_before_half_time(self):
        """UDI - MCI, 31 December 2026: DE BRUYNE and MAHREZ were called players of Udinese."""
        home = [(15,"K. LASAGNA"),(7,"S. OKAKA"),(22,"T. ARSLAN"),(37,"R. PEREYRA"),(3,"SAMIR"),(11,"WALACE")]
        away = [(20,"BERNARDO SILVA"),(17,"K. DE BRUYNE"),(26,"R. MAHREZ"),(2,"K. WALKER"),(14,"A. LAPORTE"),(22,"B. MENDY")]
        self.play(home[0],away[0],2)
        self.play(home[1],away[0],1)
        self.away(30)
        for turn in range(2):
            for k in range(36):         # the plates have changed sides, and most names are new
                self.play(away[(k*5+1)%6],home[(k+k//6+2)%6],.8,direction=-1)
        for names,key in ((home,"a"),(away,"b")):
            for name in names:
                self.assertEqual([self.f.key(p["squad"]) for p in self.f.players if p["name"]==name],[key],name)
        self.assertEqual(len(self.f.players),12)
        self.assertEqual(self.f.key(self.f.left),"b")
        # It is kept when the program is closed and opened again.
        again = PlayerForm()
        again.load(json.loads(json.dumps(self.f.dump())),lambda t:t,lambda k:{"a":"b","b":"a"}[k])
        self.assertEqual({p["name"]:again.key(p["squad"]) for p in again.players}[home[0]],"b")
        self.assertEqual(sum(again.facing.values()),sum(self.f.facing.values()))
        self.assertEqual(sum(sum(p["warna"]) for p in again.players),sum(sum(p["warna"]) for p in self.f.players))

    def test_two_men_of_one_name(self):
        """Both teams may have a number 9 of that name; up at the same time they are two."""
        twin = (9,"KANE")
        for k in range(12):
            self.play(HOME if k%2 else twin,AWAY,2)
        self.assertEqual(sorted(p["squad"] for p in self.f.players if p["name"]==twin),[0,1])

    def test_the_squads_change_places_at_half_time(self):
        self.play(HOME,AWAY,3)
        self.assertEqual((self.f.direction(),self.f.left),(1,0))
        self.away(20)
        self.play(AWAY,HOME,2,direction=-1)
        self.assertEqual((self.f.direction(),self.f.left),(-1,1))
        self.assertEqual(len(self.f.players),2)
        self.assertEqual(self.f.key(self.f.players[0]["squad"]),"a")

    def test_one_man_with_numbers_read_wrong_is_listed_once(self):
        """FCB - ARS, 30 December: these stood in the list as eleven players."""
        for number,name,times in ((27,"O. ALAGA",9),(27,"D. ALABA",79),(1,"G ALABA",12),(79,"G6. ALABA",5),(9,"R. LEWANDOWSKI",215),
                                  (7,"R.LEWANDOWSA",38),(16,"L. GORETZNA",12),(18,"L. GORETZKA",113),(8,"DANI CEBALLOS",168),(6,"DAM CEBALLOS",7)):
            for _ in range(times):
                self.f.index((number,name),0)
        self.f.tidy()
        self.assertEqual([p["name"] for p in self.f.players],
                         [(27,"D. ALABA"),(9,"R. LEWANDOWSKI"),(18,"L. GORETZKA"),(8,"DANI CEBALLOS")])

    def test_two_players_who_become_one_keep_what_they_did(self):
        f = self.f
        first,other,again = f.index((34,"O. RMAKA"),0),f.index((9,"KANE"),0),f.index((34,"KRQXA"),0)
        self.assertEqual(len(f.players),3)
        f.shooters,f.stops,f.cuts = {(1.,"a"):first,(2.,"a"):again},{(3.,"a"):other},{(4.,"b"):(again,None)}
        f.players[again]["operan"],f.shown = 2,[again,None]
        for _ in range(5):
            f.players[again]["names"]["G. XHAKA"] = f.players[again]["names"].get("G. XHAKA",0)+1
        f.settle_name(f.players[again])
        f.tidy()
        self.assertEqual([p["name"] for p in f.players],[(34,"G. XHAKA"),(9,"KANE")])
        self.assertEqual((f.shooters,f.stops,f.cuts,f.shown),({(1.,"a"):0,(2.,"a"):0},{(3.,"a"):1},{(4.,"b"):(0,None)},[0,None]))
        self.assertEqual(f.players[0]["operan"],2)
        new = PlayerForm()
        new.load(json.loads(json.dumps(f.dump())),lambda t:t,lambda k:k)
        self.assertEqual([p["name"] for p in new.players],[(34,"G. XHAKA"),(9,"KANE")])

    def test_two_players_with_one_name_stay_two(self):
        for a,b in (((11,"TORRES"),(4,"TORRES")),((22,"MARTINEZ"),(23,"MARTINEZ")),((10,"KANE"),(10,"SILVA")),((9,"S. MANE"),(19,"L. SANE")),
                    ((5,"A. SILVA"),(6,"T. SILVA"))):
            f = PlayerForm()
            f.index(a,0),f.index(b,0)
            f.tidy()
            self.assertEqual(len(f.players),2,(a,b))

    def test_passes_and_lost_balls(self):
        self.play(HOME,AWAY,1,touch=0)
        self.play((8,"NEVES"),AWAY,1,touch=0)
        self.play((8,"NEVES"),AWAY,.1,touch=1)      # one touch in a duel
        self.play((8,"NEVES"),AWAY,1,touch=0)
        silva,kane,neves = self.f.players
        self.assertEqual((silva["operan"],neves["hilang"],kane["rebut"]),(1,0,0))
        self.assertEqual(self.count(),{})
        left = self.now
        self.play((8,"NEVES"),AWAY,2,touch=1)
        self.assertEqual(self.count(),{})           # touches alone prove nothing
        self.assertTrue(self.f.lost_ball(left+.4,0,left))
        self.assertTrue(self.f.lost_ball(left+1.2,0,left))      # the same one, noted as an interception as well
        self.assertEqual(self.count(),{"NEVES":(1,0),"KANE":(0,1)})
        new = PlayerForm()
        new.load(self.f.dump(),lambda t:t,lambda k:k)
        self.assertEqual(self.count(new),self.count())

    def test_the_pass_before_a_shot(self):
        def shot(kind,between=(),wait=1.):
            """SILVA passes to NEVES, who shoots."""
            self.setUp()
            self.play(HOME,AWAY,1,touch=0)
            self.play(PARTNER,AWAY,wait,touch=0)
            for name,touch in between:
                self.play(name,AWAY,1,touch=touch)
            key = self.now,"a"
            self.shots.append((*key,9.))
            self.play(PARTNER,AWAY,1)
            self.f.follow_passes(self.now,{key:kind})
            return {r["name"]:r["did"] for r in self.f.roster({key:kind})}
        did = shot("gol")
        self.assertEqual((did["SILVA"]["assist"],did["SILVA"]["umpan"],did["NEVES"]["assist"]),(1,0,0))
        did = shot("ditepis")
        self.assertEqual((did["SILVA"]["assist"],did["SILVA"]["umpan"]),(0,1))
        self.assertEqual(shot("gol",wait=8.)["SILVA"]["assist"],0)                  # he dribbled a long way
        self.assertEqual(shot("gol",between=((PARTNER,1),(PARTNER,0)))["SILVA"]["assist"],0)    # the rival had it in between
        shot("gol")
        new = PlayerForm()
        new.load(self.f.dump(),lambda t:t+5,lambda k:k)
        self.assertEqual([new.name(i) for i in new.fed.values()],["SILVA"])

    def test_a_pass_taken_for_the_shot(self):
        """AUS - KOR, 31 December 2026: LEE passed sideways to KIM, who scored; the goal went to LEE."""
        def goal(ways,then=PARTNER):
            """SILVA has the ball 24 metres out; it goes that many metres sideways in every picture."""
            self.setUp()
            self.play(HOME,AWAY,2,ball=(80.,34.),touch=0)
            key = self.now,"a"
            self.shots.append((*key,24.))
            for n in range(1,8):
                self.play(then if n>1 else HOME,AWAY,.1,ball=(80.+n*.7,34.+n*ways))
                self.f.follow_passes(self.now,{key:"gol"})
            for _ in range(8):
                self.play(then,AWAY,.1,ball=None)
                self.f.follow_passes(self.now,{key:"gol"})
            did = {r["name"]:r["did"] for r in self.f.roster({key:"gol"})}
            return {n:(d["gol"],d["assist"]) for n,d in did.items() if d["gol"] or d["assist"]}
        self.assertEqual(goal(1.2),{"NEVES":(1,0),"SILVA":(0,1)})
        self.assertEqual(goal(-1.2),{"NEVES":(1,0),"SILVA":(0,1)})
        self.assertEqual(goal(.1),{"SILVA":(1,0)})              # straight at the goal: his own shot
        self.assertEqual(goal(1.2,then=HOME),{"SILVA":(1,0)})   # nobody else was named

    def test_a_good_chance_thrown_away(self):
        """CRO - ENG, 31 December 2026: KANE shot wide from 8.5 metres and his mark went up."""
        self.play(HOME,AWAY,2,touch=0)
        i = next(i for i,p in enumerate(self.f.players) if p["name"][1]=="SILVA")
        self.f.shooters = {(1.,"a"):i,(2.,"a"):i}
        def mark(kind):
            return next(r for r in self.f.roster({(1.,"a"):kind,(2.,"a"):"mental"}) if r["name"]=="SILVA")
        self.f.far = {(1.,"a"):8.5,(2.,"a"):5.}
        self.assertEqual((mark("melenceng")["did"]["buang"],mark("melenceng")["mark"]),(1,5.8))
        self.assertEqual(mark("ditepis")["did"]["buang"],0)
        self.f.far[1.,"a"] = 25.
        self.assertEqual(mark("melenceng")["did"]["buang"],0)

    def test_older_files_counted_too_many_lost_balls(self):
        self.play(HOME,AWAY,2,touch=0)
        data = self.f.dump()
        data["players"][0]["hilang"] = 6
        del data["losses"]
        new = PlayerForm()
        new.load(data,lambda t:t,lambda k:k)
        self.assertEqual(self.count(new),{})

    def count(self,form=None):
        return {r["name"]:(r["did"]["hilang"],r["did"]["rebut"]) for r in (form or self.f).roster({}) if r["did"]["hilang"] or r["did"]["rebut"]}

    def test_marks_tell_who_does_well(self):
        start = self.shoot(2.5)
        for i,p in enumerate(self.f.players):
            p["sentuhan"] = 20
        self.f.players[self.f.index(AWAY,1)]["hilang"] = 4
        rows = self.f.marks({(start,"a"):"gol",(start+9,"a"):"ditangkap"})
        best,poor = standouts(rows)["a"][0],standouts(rows)["b"][1]
        self.assertEqual([player_text(r) for r in best],["SILVA 7,6 (1 gol)"])
        self.assertEqual([player_text(r) for r in poor],["KANE 5,0 (4 kehilangan bola)"])

    def test_a_shot_that_went_wide_is_told_as_well(self):
        """FRA - POR, 30 December 2026, 26:12: the shot of GRIEZMANN was counted, but the list did not say so."""
        did = {**dict.fromkeys(("gol","tepat","tembakan","operan","rebut","hilang","tahan","kebobolan","gagal"),0),"tembakan":1,"rebut":1}
        self.assertEqual(reasons(did),"1 tembakan, 1 rebut bola")
        self.assertEqual(reasons({**did,"tembakan":3,"tepat":1,"gol":1}),"3 tembakan, 1 gol, 1 tembakan tepat")
        self.assertEqual(reasons({**did,"tepat":1}),"1 tembakan tepat, 1 rebut bola")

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
                         [("SILVA",10,7.6,False),("KANE",9,6.1,False)])
        self.assertEqual((marks_list(rows,"a"),marks_list(rows,"b")),("SILVA (10) 7,6","KANE (9) 6,1; PICKFORD (1) 5,6"))
        self.assertEqual(reasons(rows[0]["did"]),"1 gol")
        self.assertEqual(len(self.f.marks(results)),sum(r["sure"] for r in rows))

    def test_nonsense_on_the_plate_of_a_listed_player_is_still_him(self):
        """LIV - ATA, 31 December 2026: the second goal of ILICIC went to a J. MIDE."""
        first = self.f.index((72,"J. MZXE"),0)                      # before his name was ever read well
        self.f.players[first]["names"]["J. MZXE"] = 40
        i = self.f.index((72,"J. ILICIC"),0)
        self.assertNotEqual(i,first)
        self.f.players[i]["names"]["J. ILICIC"] = 29
        self.f.shooters[5.,"a"] = first
        self.assertEqual(self.f.index((72,"J. ILICIC"),0),i)
        self.f.tidy()
        self.assertEqual([p["name"] for p in self.f.players],[(72,"J. ILICIC")])
        self.assertEqual(self.f.name(self.f.shooters[5.,"a"]),"J. ILICIC")
        self.assertEqual(self.f.index((72,"QORTW"),0),0)
        self.assertEqual(self.f.index((72,"FABINHO"),0),1)          # a real name: only the number was read wrong
        self.assertEqual(self.f.index((72,"QORTW"),1),2)            # the other team

    def test_a_striker_whose_91_is_read_as_1_is_no_keeper(self):
        """LIV - ATA, 31 December 2026: 65 pictures said 91 and 52 said 1."""
        i = self.f.index((91,"D. ZAPATA"),0)
        self.f.players[i]["numbers"] = {91:65,1:80}
        self.f.settle_name(self.f.players[i])
        self.assertEqual(self.f.players[i]["name"],(91,"D. ZAPATA"))
        self.assertFalse(self.f.is_keeper(i))
        self.assertTrue(self.f.is_keeper(self.f.index((13,"ADRIAN"),1)))

    def test_a_defender_is_no_keeper_after_opening_again(self):
        """LIV - ATA, 31 December 2026: only the last places were kept, and T. ALEXANDER-ARNOLD had just defended his goal."""
        self.f.votes = [[300,0],[0,300]]
        i = self.f.index((66,"T. ALEXANDER-ARNOLD"),0)
        self.f.players[i]["times"] = 7
        self.f.players[i]["depth"].extend([84.]*60+[4.]*30)
        self.assertFalse(self.f.is_keeper(i))
        again = PlayerForm()
        again.load(json.loads(json.dumps(self.f.dump())),lambda t:t,lambda k:k)
        self.assertLessEqual(len(again.players[0]["depth"]),20)
        self.assertFalse(again.is_keeper(0))
        self.f.players[i]["depth"].extend([4.]*200)
        self.assertFalse(self.f.is_keeper(i))   # a known defender, wherever he is
        i = self.f.index((77,"QWERTZ"),0)
        self.f.players[i]["times"] = 7
        self.f.players[i]["depth"].extend([4.]*200)
        self.assertTrue(self.f.is_keeper(i))
        self.f.players[i]["naik"] = 1           # he had the ball up front
        self.assertFalse(self.f.is_keeper(i))

    def test_teams_side_by_side(self):
        did = dict.fromkeys(("hilang","gagal","dilewati"),0)
        rows = [dict(team=k,name=f"{k.upper()}{i}",mark=6.+i/2,did=dict(did)) for k in "ab" for i in range(4)]
        names = dict(a="LIV",b="KOL")
        self.assertEqual(squads_text(rows,names),"NILAI PEMAIN:  LIV 6,8 (terbaik A3 7,5, A2 7,0)   |   KOL 6,8 (terbaik B3 7,5, B2 7,0)")
        rows[4]["did"].update(hilang=2,dilewati=1)
        rows[0]["did"].update(hilang=1)
        self.assertEqual(squads_text(rows,names).split("\n")[1],"SERING SALAH SELAMA LAGA:  KOL B0 (2 kehilangan bola, 1 kali dilewati)")
        rows[1]["mark"] = None                  # too few of them seen
        self.assertEqual(squads_text(rows,names),"")

    def recent(self):
        """FRA - UKR, 31 December 2026: RABIOT lost the ball at 60, 82 and 84, just before the goal of DOVBYK."""
        form = PlayerForm()
        form.votes = [[SURE*2,0],[0,SURE*2]]
        for squad,number,name in ((0,14,"RABIOT"),(0,16,"MAIGNAN"),(1,11,"DOVBYK"),(1,8,"MALINOVSKYI")):
            i = form.index((number,name),squad)
            form.players[i]["sentuhan"] = 20
        for minute in range(55,86):
            form.follow_clock(minute*10.,minute)
        form.losses = {(600.,"a"):(0,2),(820.,"a"):(0,None),(840.,"a"):(0,3)}
        form.shooters,form.fed = {(845.,"b"):2},{(845.,"b"):3}
        return form

    def test_who_goes_up_and_down_of_late(self):
        form,names = self.recent(),dict(a="FRA",b="UKR")
        rows = {r["name"]:r for r in form.lately({(845.,"b"):"ditepis"})}
        self.assertEqual({n:r["kind"] for n,r in rows.items()},{"RABIOT":"salah","DOVBYK":"naik","MAIGNAN":"naik"})
        self.assertEqual(list(rows)[-1],"MAIGNAN")      # a keeper after the others
        self.assertEqual((rows["RABIOT"]["wrong"],rows["RABIOT"]["change"]),(2,-.5))        # not the one at 60
        self.assertEqual(rows["DOVBYK"]["change"],.5)
        self.assertEqual(lately_text(rows.values(),names),
                         "NAIK 15 MENIT TERAKHIR:  FRA MAIGNAN +0,6 (1 penyelamatan)   |   UKR DOVBYK +0,5 (1 tembakan tepat)\n"
                         "SERING SALAH 15 MENIT TERAKHIR:  FRA RABIOT (2 kehilangan bola)")
        self.assertEqual(lately_list(rows.values(),"a","salah"),"RABIOT (14) -0.50: 2 kehilangan bola")
        self.assertEqual(lately_list(rows.values(),"b","turun"),"")

    def test_a_ball_on_its_way_out_is_no_shot(self):
        """ENG - ARG, 56:25 and 64:46; and WAL - BEL, picture 397, which was one."""
        form = PlayerForm()
        def front(*run):
            form.trail.clear()
            form.trail.extend((10.+t,d,y) for t,d,y in run)
            return form.before_goal(0,10.)
        self.assertIsNone(front((-.9,9,24),(-.7,12,25),(-.4,22,29),(-.2,18,32)))
        self.assertIsNone(front((-.6,2,24),(-.4,5,21),(0.,11,18)))
        self.assertIsNotNone(front((-.8,13,32),(-.4,11,31),(0.,8,30)))
        self.assertIsNotNone(front((-1.,6,19),(-.7,8,21),(-.5,8,27),(-.2,8,31),(0.,8,34)))     # MEX - SCO, 728: a goal

    def test_a_busy_keeper_does_not_reach_ten_at_once(self):
        did = dict.fromkeys(WORTH,0)
        self.assertAlmostEqual(worth(did|dict(tahan=3)),1.8)
        self.assertAlmostEqual(worth(did|dict(tahan=12,kebobolan=3)),1.8+9*.2-1.2)

    def test_room_for_the_shooter(self):
        """FRA - UKR, 84:34: DOVBYK had five and a half metres; that is up to whoever was nearest."""
        form,shot = self.recent(),(845.,"b")
        form.changes.append((840.,0,0))
        story = dict(ruang=5.5,sendiri=True)
        form.far[shot] = 25.
        form.left_free(846.,{shot:story})
        self.assertFalse(form.roomy)            # from too far out
        form.far[shot] = 15.5
        form.left_free(846.,{shot:dict(ruang=4.,sendiri=True)})
        form.left_free(846.,{shot:dict(ruang=5.5,sendiri=False)})
        form.left_free(846.,{shot:None})
        self.assertFalse(form.roomy)
        form.left_free(846.,{shot:story})
        self.assertEqual(form.roomy,{shot:0})
        did = lambda kind:next(r["did"] for r in form.roster({shot:kind}) if r["name"]=="RABIOT")
        self.assertEqual(did("ditepis")["ruang"],1)
        form.marking[shot] = 0
        self.assertEqual((did("gol")["ruang"],did("gol")["lepas"]),(0,1))       # not blamed twice
        again = PlayerForm()
        again.load(json.loads(json.dumps(form.dump())),lambda t:t+1000,lambda k:k)
        self.assertEqual(again.roomy,{(1845.,"b"):0})

    def test_a_goal_does_not_lift_its_scorer(self):
        form = self.recent()
        change = lambda kind:{r["name"]:r["change"] for r in form.lately({(845.,"b"):kind})}["DOVBYK"]
        self.assertEqual(change("gol"),change("ditepis"))

    def test_nothing_of_late_without_a_clock(self):
        form = self.recent()
        form.minutes.clear()
        self.assertIsNone(form.lately({}))
        self.assertEqual((lately_text(None,{}),lately_list(None,"a","naik")),("",""))

    def test_a_minute_read_too_high_is_dropped(self):
        form = self.recent()
        form.follow_clock(851.,98.)
        form.follow_clock(852.,None)
        form.follow_clock(860.,86.)
        self.assertEqual([m for _,m in form.minutes][-2:],[85,86.])

    def test_the_minutes_survive_opening_again(self):
        again = PlayerForm()
        again.load(json.loads(json.dumps(self.recent().dump())),lambda t:t+1000,lambda k:k)
        again.follow_clock(1855.,85.5)
        self.assertEqual((again.minutes[0],again.minutes[-1]),((1550.,55),(1855.,85.5)))
        self.assertEqual([r["name"] for r in again.lately({}) if r["kind"]=="salah"],["RABIOT"])

    def test_a_listed_keeper_named_once_is_shown(self):
        """KOL - LIV, 31 December 2026: ADRIAN was missing from the list."""
        self.f.votes = [[300,0],[0,300]]
        for number,name,pictures in ((13,"ADRIAN",8),(17,"QWERTZ",8)):
            p = self.f.players[self.f.index((number,name),0)]
            p["times"],p["names"][name] = 1,pictures
        rows = lambda:[(r["name"],r["mark"],r["keeper"]) for r in self.f.roster({})]
        self.assertEqual(rows(),[("ADRIAN",None,True)])
        self.f.players[0]["names"]["ADRIAN"] = 3
        self.assertEqual(rows(),[])

    def test_a_player_named_often_gets_a_mark(self):
        """KOR - HUN, 30 December 2026: half of Hungary had no mark, for the ball was rarely seen at their feet."""
        self.f.votes = [[300,0],[0,300]]
        for number,name,times,pictures in ((39,"A. SZALAI",30,500),(20,"R. SALLAI",17,230),(5,"LANG",2,300),(6,"VIDA",9,12)):
            p = self.f.players[self.f.index((number,name),0)]
            p["times"],p["names"][name] = times,pictures
        self.f.index((39,"XQ RT"),0)                                # the number 39 read wrong
        self.f.players[-1].update(times=3,names={"XQ RT":40})
        found = lambda:{r["name"]:r["mark"] for r in self.f.roster({})}
        self.assertEqual(found(),{"A. SZALAI":6.,"R. SALLAI":6.,"LANG":None,"VIDA":None})
        self.assertEqual(self.f.marks({}),[])                       # too little to call him good or poor
        self.f.stops[1.,"a"] = 2
        self.f.losses[2.,"a"] = 3,None
        self.assertEqual({**found(),"A. SZALAI":0,"R. SALLAI":0},{"A. SZALAI":0,"R. SALLAI":0,"LANG":6.2,"VIDA":5.8})

    def test_who_shoots_and_whose_passes_are_cut_off(self):
        """The plate names the receiver as soon as the ball is kicked."""
        self.play(HOME,AWAY,2)
        self.play((8,"NEVES"),AWAY,1)
        self.f.cut(3.,1,2.1)                # Silva's pass to Neves, taken by Kane
        self.assertEqual([self.f.name(i) for i in self.f.cuts[3.,"b"]],["SILVA","KANE"])
        self.f.shooters.update({(5.,"a"):0,(6.,"a"):0,(7.,"a"):0})
        rows = self.f.actions({(5.,"a"):"gol",(6.,"a"):"ditepis",(7.,"a"):"melenceng"})
        self.assertEqual(rows[0],dict(team="a",name="SILVA",number=10,place="d",tembakan=3,tepat=2,gol=1,dipotong=1,memotong=0,mematikan=0,gagal=0,dilewati=0,melewati=0))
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
        row = lambda team,name,shots,aimed,goals:dict(team=team,name=name,number=9,tembakan=shots,tepat=aimed,gol=goals,dipotong=0,memotong=0,mematikan=0,gagal=0)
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
        self.assertEqual(row["pemain_bagus_a"],"SILVA 9,2 (2 gol)")
        self.assertEqual(row["pemain_kurang_b"],"")
        self.assertEqual((row["pemain_tembakan_a"],row["pemain_dipotong_a"]),("SILVA (10) 2",""))
        self.p.cuts.fresh.append((self.now,1,1.))
        self.play(1)
        self.assertEqual(self.p.players_stats()["pemain_dipotong_a"],"SILVA (10) 1")

    def test_a_ball_lost_by_the_team_lowers_the_mark_of_the_player(self):
        self.play(3)
        self.p.cuts.turned.append((self.now-1,0,self.now-1.5))
        self.play(3)
        self.assertEqual([self.p.form.name(i) for who in self.p.form.losses.values() for i in who],["SILVA","KANE"])
        did = {r["name"]:r["did"] for r in self.p.form.roster({})}
        self.assertEqual(did["SILVA"]["hilang"],1)      # KANE never touched the ball here, so he is not listed yet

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


class PlayerFormKeeperTests(unittest.TestCase):
    def test_saves_go_to_the_real_keeper(self):
        """FCB - ARS, 30 December: LAND was read once as number 1, before B. LENO."""
        from player_form import PlayerForm
        f = PlayerForm()
        f.votes = [[300,0],[0,300]]
        f.index((1,"LAND"),0)
        for _ in range(8):
            f.index((1,"B. LENO"),0)
        rows = f.roster({(10.,"b"):"ditangkap",(20.,"b"):"ditepis",(30.,"b"):"gol"})
        self.assertEqual([(r["name"],r["did"]["tahan"],r["did"]["kebobolan"]) for r in rows],[("B. LENO",2,1)])
