import csv
import tempfile
import unittest
from pathlib import Path

from cek_peluang import by_possession, by_weakness, possession_report, weakness_report
from chance_tracker import chance_text
from defense_tracker import Attack
from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from weak_spots import WeakSpots, live_signal, signal_text, weak_detail, weak_text, words


def match(teams=("Merah","Putih")):
    p = MatchPatterns()
    p.tracker.teams = teams
    return p


FAR_AWAY = [(50.,4+7*i) for i in range(8)]


def attack(spots,t,gap,direction=1,team=0,n=8,shots=(),x=85.,step=.17,mate=.5):
    """The ball in front of the goal that team (0 = a) attacks, a defender gap metres away."""
    side = direction if team==0 else -direction
    at = lambda u:u if side==1 else 105-u
    for i in range(n):
        spots.observe(t+i*step,(at(x),30.),[(team,at(x-mate),30.)],
                      [(at(x-mate),30.),(at(x+gap),30.),*((at(u),v) for u,v in FAR_AWAY)],direction,shots)
    return t+n*step


class SpaceTests(unittest.TestCase):
    def test_room_is_noted_for_the_defending_team_on_either_side(self):
        for direction in (1,-1):
            for team in (0,1):
                with self.subTest(direction=direction,team=team):
                    s = WeakSpots()
                    attack(s,10,5,direction,team)
                    s.close()
                    self.assertEqual([(i,round(room)) for _,i,room in s.attacks],[(1-team,5)])

    def test_midfield_short_sight_and_few_people_do_not_count(self):
        s = WeakSpots()
        attack(s,10,5,x=60.)
        attack(s,20,5,n=3)
        for i in range(8):
            s.observe(30+i*.17,(85.,30.),[(0,84.5,30.)],[(84.5,30.)],1)
        attack(s,40,5,direction=None)
        s.close()
        self.assertEqual(s.attacks,[])
        self.assertIsNone(s.told)

    def test_the_flight_of_a_shot_is_left_out(self):
        s,shots = WeakSpots(),[]
        end = attack(s,10,1.5,shots=shots)
        shots.append((end,"a",15.))
        attack(s,end+.1,8,shots=shots)
        s.close()
        self.assertEqual([round(room,1) for *_,room in s.attacks],[1.5])

    def test_message_only_with_a_free_attacker_on_the_ball(self):
        for gap,mate,expected in ((5,.5,True),(3.2,.5,False),(5,6,False)):
            s = WeakSpots()
            attack(s,10,gap,mate=mate)
            self.assertEqual(s.told is not None,expected,(gap,mate))


class LeftBehindTests(unittest.TestCase):
    def through(self,front=(),keeper=True,direction=1,team=0,n=5,x=85.,near=.5,behind=3,y=30.):
        """The ball x metres along, that many defenders behind it and those in front."""
        s = WeakSpots()
        side = direction if team==0 else -direction
        at = lambda u:u if side==1 else 105-u
        rivals = [(at(x-5-i),20.+6*i) for i in range(behind)]+[(at(u),32.) for u in front]
        mates = [(at(x-near),y),(at(60.),10.),(at(58.),40.),(at(50.),50.)]
        people = mates+rivals+([(at(101.),34.)] if keeper else [])
        for i in range(n):
            s.observe(10+i*.17,(at(x),y),[(team,*p) for p in mates]+[(1-team,*p) for p in rivals],people,direction)
        return s

    def test_an_attacker_past_the_defence_on_either_side(self):
        for direction in (1,-1):
            for team in (0,1):
                with self.subTest(direction=direction,team=team):
                    s = self.through(direction=direction,team=team)
                    self.assertEqual([i for _,i in s.beaten],[1-team])
                    self.assertEqual(s.through[1:],(team,0))
        self.assertEqual(self.through(front=(92.,)).through[2],1)

    def test_not_while_defenders_are_there_or_cannot_be_seen(self):
        for name,case in dict(two=dict(front=(90.,93.)),keeper_unseen=dict(keeper=False),short=dict(n=2),
                              far=dict(x=62.),nobody_on_the_ball=dict(near=6),wing=dict(y=5.),few_behind=dict(behind=1)).items():
            with self.subTest(name):
                self.assertEqual(self.through(**case).beaten,[])

    def test_ball_played_ahead_of_the_runner(self):
        """MEX against BRA: only seven people in the picture and the ball up to five metres in front."""
        for name,near,speed,rival,seen in (("through",4.7,8,9.,True),("lies still",4.7,0,9.,False),
                                           ("defender first",4.7,8,2.,False),("too far",7.,8,9.,False)):
            with self.subTest(name):
                s = WeakSpots()
                for i in range(5):
                    x = 78+speed*i*.2
                    mates,rivals = [(x-near,34.),(70.,22.)],[(x-rival,35.),(72.,49.),(66.,20.),(60.,30.)]
                    s.observe(10+i*.2,(x,34.),[(0,*p) for p in mates]+[(1,*p) for p in rivals],mates+rivals+[(100.,34.)],1)
                self.assertEqual(bool(s.beaten),seen)
                self.assertEqual(s.attacks+s.rows,[])       # too few people to judge the room

    def test_one_breakthrough_is_one_signal(self):
        s = self.through(n=20)
        self.assertEqual(len(s.beaten),1)
        self.assertEqual([kind for kind,*_ in s.queue].count("bek ketinggalan"),1)
        self.assertEqual(live_signal(s,("ARG","ESP"),14,True),"BEK ESP KETINGGALAN!  ARG lolos, tinggal kiper")
        self.assertEqual(live_signal(s,("ARG","ESP"),14,False),"")
        self.assertEqual(live_signal(s,("ARG","ESP"),20,True),"")


class OutrunTests(unittest.TestCase):
    def race(self,speed=8.,front=0,start=62.,direction=1,team=0,rival=6.,n=8,y=30.,people=6):
        """The ball runs from start at that speed; front defenders before it, the others behind."""
        s = WeakSpots()
        side = direction if team==0 else -direction
        turn = lambda u,v:(u,v) if side==1 else (105-u,68-v)
        for i in range(n):
            x = start+speed*.2*i
            mates,rivals = [(x-4,y),(55.,20.)],[(x-rival,y+1),(58.,40.),(57.,25.),(56.,50.)]+[(98.,20.+5*k) for k in range(front)]
            men = [(team,*turn(*p)) for p in mates]+[(1-team,*turn(*p)) for p in rivals]
            s.observe(10+i*.2,turn(x,y),men,[p[1:] for p in men][:people+front],direction)
        return s

    def test_a_ball_behind_a_high_line_on_either_side(self):
        for direction in (1,-1):
            for team in (0,1):
                with self.subTest(direction=direction,team=team):
                    s = self.race(direction=direction,team=team)
                    self.assertEqual(s.race[1:],(team,0))
                    self.assertEqual([row for row in s.queue if row[0]=="kalah lari"],[("kalah lari",1-team,0)])
                    self.assertIsNone(s.through)            # the keeper is not in the picture yet

    def test_no_race(self):
        for name,case in dict(slow=dict(speed=3.),two_in_front=dict(front=2),defender_has_it=dict(rival=1.),
                              wing=dict(y=5.),far=dict(start=45.,n=6),short=dict(n=5),few_people=dict(people=4)).items():
            with self.subTest(name):
                self.assertIsNone(self.race(**case).race)

    def test_a_defender_playing_it_back_is_no_race(self):
        """The ball runs at the goal just the same, but the defenders played it themselves."""
        def play(before,during=(),**kind):
            s = WeakSpots()
            for i in range(14):
                x = 62.+(0 if i<5 else 1.6*(i-5))
                mates,rivals = [(x-4,30.),(55.,20.)],[(x-3,31.),(58.,40.),(57.,25.),(56.,50.)]
                men = [(0,*p) for p in mates]+[(1,*p) for p in rivals]
                s.observe(10+i*.2,(x,30.),men,mates+rivals,1,(),False,-1,before if i<5 else during[i-5] if i-5<len(during) else None)
            return s
        self.assertIsNone(play(1).race)                 # a defender
        self.assertEqual(play(0).race[1:],(0,0))        # an attacker
        self.assertEqual(play(None).race[1:],(0,0))     # nobody was seen on the ball
        self.assertEqual([play(who).fired[0][-1] for who in (0,None)],["penyerang","tidak terlihat"])
        self.assertEqual(play(1,(0,0)).race[1:],(0,0))  # he lost it, and the attacker runs on

    def test_the_danger_is_over_once_the_defenders_have_the_ball(self):
        for touches,over in (((1,1),True),((1,),False),((0,0),False),((1,0),False)):
            s = self.race()
            s.told,s.through = s.race,s.race
            for i,team in enumerate(touches):
                s.observe(11.6+i*.2,None,(),(),1,owner=-1,touch=team)
            self.assertEqual([row is None for row in (s.race,s.through)],[over]*2,touches)
        s = self.race()
        s.observe(11.6,None,(),(),1,owner=1)            # confirmed control needs no second look
        self.assertIsNone(s.race)

    def test_words(self):
        s = self.race(front=1)
        self.assertEqual(live_signal(s,("ARG","ESP"),11.5,True),"BEK ESP KALAH LARI!  ARG lari ke gawang, tinggal 1 orang di depannya")
        self.assertEqual(live_signal(s,("ARG","ESP"),20,True),"")
        self.assertIn("tidak ada yang menghadang",signal_text(*self.race().queue[0],("ARG","ESP")))


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.p = match()
        self.s = self.p.weak

    def signs(self,now=100):
        return [signs for signs,_ in self.s.judge(self.p,now)]

    def test_nothing_is_said_without_enough_to_go_by(self):
        self.s.attacks = [(t,1,6.) for t in range(5)]
        self.s.conceded(5,"b")
        self.assertEqual(self.signs(),[None,None])
        self.assertEqual(weak_text("XY",self.signs()),("TITIK LEMAH:  belum cukup terbaca",""))

    def test_space_must_be_clearly_more_than_normal(self):
        self.s.attacks = [(t,1,6.) for t in range(6)]+[(t,0,6. if t%2 else 1.) for t in range(6)]
        self.assertEqual(self.signs(),[[],["ruang kosong"]])
        self.assertEqual(weak_text(("ARG","ESP"),self.signs()),
                         ("TITIK LEMAH:  ESP ruang kosong  ·  ARG belum ada","SEDANG"))
        self.assertIn("6 dari 6 serangan",weak_detail("ESP",self.s.judge(self.p,100)[1]))

    def test_space_does_not_come_and_go(self):
        found = lambda text:WeakSpots.spacious([6. if c=="x" else 1. for c in text])
        # EVE-ROM: announced after four attacks, and the fifth was marked closely.
        for n in range(1,12):
            self.assertFalse(found("xxxx-x-xxxx"[:n]),n)
        self.assertTrue(found("xxxxxx"))
        self.assertTrue(found("xxxxxx--"))          # 75%, still more than normal
        self.assertFalse(found("xxxxxx---"))
        self.assertFalse(found("xxxxxx---xx"))      # and it has to be clear again to return

    def test_keeper_needs_goals_and_few_saves(self):
        self.s.conceded(10,"b")
        self.s.conceded(20,"b")
        self.assertEqual(self.signs(),[None,["kiper"]])
        for t in (30,40,50):
            self.p.shots.done.append((t,"a",12.))
            self.p.results.results[t,"a"] = "ditangkap"
        self.assertEqual(self.signs(),[None,[]])

    def test_screen_line_and_message(self):
        self.p.tracker.orientation.confirmed = True
        self.s.attacks = [(t,1,6.) for t in range(6)]
        self.s.conceded(10,"b")
        self.s.conceded(20,"b")
        self.s.remember(self.p,90)
        self.assertEqual(chance_text(self.p,("ARG","ESP"),90.5),
                         ("SINYAL   ESP BANYAK RUANG KOSONG:  6 dari 6 serangan lawan diberi ruang 3 meter atau lebih","SINYAL"))
        self.p.paused = "Dugaan replay"
        for t in (91,99):
            self.s.remember(self.p,t)       # one after the other, also during a replay
        self.assertEqual(chance_text(self.p,("ARG","ESP"),99.5)[0],"SINYAL   KIPER ESP LEMAH:  2 gol dari 2 tembakan ke kiper")
        self.p.paused = ""
        self.s.remember(self.p,108)
        self.assertEqual([kind for kind,*_ in self.s.queue],["ruang kosong!","kiper!"])
        self.assertEqual(chance_text(self.p,("ARG","ESP"),108.5),
                         ("TITIK LEMAH:  ESP ruang kosong, kiper  ·  ARG belum terbaca","TINGGI"))
        self.s.told = 109.,0,4.6
        self.assertEqual(chance_text(self.p,("ARG","ESP"),110)[0],
                         "SINYAL   RUANG KOSONG!  ARG bebas 5 meter di depan gawang ESP")
        self.s.through = 109.,0,1
        self.assertIn("BEK ESP KETINGGALAN!  ARG lolos, tinggal 1 bek dan kiper",chance_text(self.p,("ARG","ESP"),110)[0])
        self.assertIn("TITIK LEMAH",chance_text(self.p,("ARG","ESP"),112)[0])

    def attacks(self,results,key="a"):
        """Finished attacks of one team: x reached the box, - was stopped, ? was lost from sight."""
        for c in results:
            t = 10.+5*len(self.p.attacks.done)
            attack = Attack(1 if key=="a" else -1,t-3,t-5,[(t-3,"ab".index(key))])
            attack.result,attack.ended = {"x":"masuk","-":"gagal","?":"putus"}[c],t
            attack.entered = t if c=="x" else None
            self.p.attacks.done.append((t,key,"serangan",attack))

    def test_attack_that_hardly_reaches_the_box(self):
        """USA-NOR: four attacks of Norway without one in the box, then it came through."""
        self.p.tracker.orientation.confirmed = True
        names = ("NOR","USA")
        self.attacks("---??")
        self.s.remember(self.p,100)
        self.assertEqual((self.s.stuck,self.s.queue),({},[]))       # three, the others are unknown
        self.attacks("-")
        self.s.remember(self.p,101)
        self.assertEqual([signal_text(*row,names) for row in self.s.queue],
                         ["SERANGAN NOR BUNTU:  0 dari 4 serangan masuk kotak"])
        self.assertEqual(chance_text(self.p,names,101.5),
                         ("SINYAL   SERANGAN NOR BUNTU:  0 dari 4 serangan masuk kotak","SINYAL"))
        self.s.remember(self.p,110)
        self.assertTrue(chance_text(self.p,names,110)[0].endswith("  ·  serangan NOR buntu (0 dari 4)"))
        self.assertEqual(len(self.s.queue),1)                       # said once
        self.p.shots.done += [(111.,"a",9.),(112.,"a",9.)]
        self.attacks("x")
        self.s.remember(self.p,113)
        self.assertNotIn("buntu",chance_text(self.p,names,120)[0])

    def test_every_box_entry_counts(self):
        """NOR-USA: entries without a followed attack were left out, and the signal was wrong."""
        def cross(t,key="a"):
            self.p.entries.events.append((t,key))
            self.p.entries.origins[t] = [((t-1,"ab".index(key)),),None]
        self.attacks("----")                                        # at 7-10, 12-15, 17-20 and 22-25 seconds
        self.assertEqual(self.p.reached(100)["a"],(0,4))
        cross(50.)                                                  # after a corner
        cross(54.)                                                  # out and in again
        self.assertEqual(self.p.reached(100)["a"],(1,5))
        cross(14.)                                                  # the second one did reach the box
        cross(60.,"b")
        self.assertEqual(self.p.reached(100),{"a":(2,5),"b":(1,1)})
        self.s.remember(self.p,100)
        self.assertEqual((self.s.stuck,self.s.queue),({},[]))
        self.assertEqual(self.p.reached(40)["a"],(1,4))             # as it was then
        self.p.entries.origins[14.] = [((13.,1),(13.5,1)),1]        # the defenders' own ball
        self.assertEqual(self.p.reached(40)["a"],(0,4))
        self.attacks("x")
        cross(self.p.attacks.done[-1][0]+3)
        self.assertEqual(self.p.reached(40)["a"],(1,5))             # one attack, seen both ways

    def test_stuck_attack_does_not_come_and_go(self):
        self.attacks("-x--","b")
        self.s.remember(self.p,98)
        self.assertEqual(self.s.stuck,{})                           # too early to say
        self.attacks("--","b")
        self.s.remember(self.p,100)
        self.assertEqual(self.s.stuck,{1:(1,6)})
        self.attacks("x","b")
        self.s.remember(self.p,102)
        self.assertEqual(self.s.stuck,{1:(2,7)})                    # still far below normal
        self.attacks("x","b")
        self.s.remember(self.p,104)
        self.assertEqual(self.s.stuck,{})
        self.assertEqual([signal_text(*row,("NOR","USA")) for row in self.s.queue],
                         ["SERANGAN USA BUNTU:  1 dari 6 serangan masuk kotak"])
        other = match()
        self.p,self.s = other,other.weak
        self.attacks("x-x-")
        self.s.remember(other,100)
        self.assertEqual(self.s.stuck,{})                           # half of them is normal

    def test_often_left_behind_is_a_weakness(self):
        self.s.beaten = [(10,1),(40,1),(50,0),(55,0)]
        self.assertEqual(self.signs(),[None,None])      # BEL-NED: twice came within a minute, for both
        self.s.beaten.append((60,1))
        self.assertEqual(self.signs(),[None,["bek ketinggalan"]])
        self.assertEqual(signal_text("bek ketinggalan!",1,"3 kali lawan lolos dari bek",("ARG","ESP")),
                         "BEK ESP SERING KETINGGALAN:  3 kali lawan lolos dari bek")

    def test_earlier_signs_do_not_change_and_are_logged(self):
        self.s.remember(self.p,50)
        self.s.attacks = [(t,1,6.) for t in range(6)]
        self.s.remember(self.p,60)
        self.assertEqual(self.s.shown(55),(None,None))
        row = self.s.stats(61)
        self.assertEqual((row["titik_lemah_a"],row["titik_lemah_b"],row["serangan_diberi_ruang_b"]),("","ruang kosong",6))
        self.assertEqual(words([]),"tidak ada")

    def test_survives_a_restart_also_with_an_older_file(self):
        self.s.attacks = [(10.,1,6.)]
        self.s.conceded(12.,"b")
        self.s.beaten = [(11.,1)]
        data = snapshot(self.p)
        new = match(("Putih","Merah"))
        restore(new,data,100,True)
        self.assertEqual((new.weak.attacks,new.weak.goals,new.weak.beaten),([(110.,0,6.)],[(112.,0)],[(111.,0)]))
        del data["spaces"],data["conceded"],data["beaten"]
        restore(match(),data,0)


class CheckTests(unittest.TestCase):
    def test_the_signs_are_compared_with_goals(self):
        with tempfile.TemporaryDirectory() as folder:
            base = dict(pola="SERANG",laga="1",pemetaan_tim="Warna papan",warna_a="Merah",warna_b="Putih",peluang_a="")
            self.write(Path(folder)/"x_15s.csv",[
                dict(base,waktu="10:00:00",titik_lemah_a="tidak ada",titik_lemah_b="ruang kosong + kiper"),
                dict(base,waktu="10:05:00",titik_lemah_a="",titik_lemah_b="kiper")])
            self.write(Path(folder)/"x_gol.csv",[dict(waktu="10:00:40",laga="1",tim="a",detik_sebelum_papan="10",
                                                     warna_a="Merah",warna_b="Putih")])
            text = weakness_report(by_weakness(folder))
        self.assertIn("ruang kosong    100% (1 dari 1",text)
        self.assertIn("50% (1 dari 2",text)
        self.assertIn("0% (0 dari 1",text)
        self.assertIn("Belum ada data",weakness_report([]))

    def test_holding_the_ball_is_compared_with_goals(self):
        with tempfile.TemporaryDirectory() as folder:
            base = dict(pola="SERANG",laga="1",pemetaan_tim="Sisi lapangan",warna_a="Merah",warna_b="Putih")
            self.write(Path(folder)/"x_15s.csv",[
                dict(base,waktu="10:00:00",pegang_bola_a="6.0",pegang_bola_b="1.0"),
                dict(base,waktu="10:05:00",pegang_bola_a="1.0",pegang_bola_b="4.0"),
                dict(base,waktu="10:06:00",pegang_bola_a="0.5",pegang_bola_b="0.0")])     # hardly seen
            self.write(Path(folder)/"x_gol.csv",[dict(waktu="10:00:40",laga="1",tim="a",detik_sebelum_papan="10",
                                                     warna_a="Merah",warna_b="Putih")])
            text = possession_report(by_possession(folder))
        self.assertIn("lebih banyak    50% (1 dari 2",text)
        self.assertIn("lebih sedikit   0% (0 dari 2",text)
        self.assertIn("Belum ada data",possession_report([]))

    @staticmethod
    def write(path,rows):
        with path.open("w",newline="",encoding="utf-8") as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    unittest.main()
