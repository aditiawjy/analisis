import unittest
from collections import deque
from types import SimpleNamespace as NS

from situasi import Reading, Situation, openness_text, read


class SituationTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.samples = [NS(time=10.,seen=True,absolute=50.,owner=-1,counter=False)]
        self.p = NS(paused="",quality=deque([(10.,True,True,False,"")]),samples=deque(),
                    tracker=NS(teams=("Merah","Biru"),direction=1,body=None,
                               orientation=NS(manual=False,confirmed=True,conflict=False)),
                    entries=NS(events=self.events,touches=deque(),origin=lambda *a:self.kind),
                    possession=NS(history=self.samples),attacks=NS(active=None,during=lambda *a:self.found),shots=NS(done=[]))
        self.kind = "serangan"
        self.found = {"a":[],"b":[]}

    def push(self,team):
        move = NS(attacking_side=lambda:team)
        self.p.samples.extend((8+i*.25,.25,move) for i in range(8))

    def test_owner_and_place_decide_attack(self):
        self.samples[0].owner = 0
        for place,title in ((90.,"MERAH MENYERANG"),(20.,"MERAH PEGANG BOLA DI BELAKANG"),
                            (50.,"MERAH PEGANG BOLA DI TENGAH")):
            self.samples[0].absolute = place
            self.assertEqual(read(self.p,10.).title,title)
        self.samples[0].owner,self.samples[0].absolute = 1,20.
        self.assertEqual(read(self.p,10.).title,"BIRU MENYERANG")
        self.assertEqual(read(self.p,10.,{"Biru":"UKR"}).title,"UKR MENYERANG")

    def test_running_attack_keeps_its_team_when_the_holder_is_unseen(self):
        self.samples[0].absolute = 90.
        votes = [2,0]
        self.p.attacks.active = NS(side=1,kind=lambda d:"serangan",votes=lambda team:votes)
        self.assertEqual(read(self.p,10.).title,"MERAH MENYERANG")
        votes[0] = 1
        self.assertEqual(read(self.p,10.).title,"KEMUNGKINAN MERAH MENYERANG")
        self.samples[0].absolute = 50.
        self.assertEqual(read(self.p,10.).title,"BOLA DI TENGAH")

    def test_attack_straight_after_the_other_sides_is_an_answer(self):
        self.samples[0].owner,self.samples[0].absolute = 0,90.
        self.found["a"] = [NS(began=9.,ended=None,entered=None,best=80.)]
        self.assertNotIn("membalas",read(self.p,10.).detail)
        self.found["b"] = [NS(began=2.,ended=5.,entered=None,best=80.)]
        self.assertIn("Langsung membalas serangan Biru.",read(self.p,10.).detail)

    def test_movement_alone_is_only_a_guess(self):
        self.push(0)
        self.assertEqual(read(self.p,10.).title,"KEMUNGKINAN MERAH MENYERANG")

    def test_leaving_own_box_is_not_an_attack(self):
        self.push(0)
        self.samples[0].seen = False
        self.p.tracker.body = NS(pitch=NS(outline=NS(side=-1),view=None))
        self.assertEqual(read(self.p,10.).level,"bangun")
        self.p.tracker.body.pitch.outline.side = 1
        self.assertEqual(read(self.p,10.).level,"mungkin")

    def test_control_ends_when_ball_is_lost_or_contested(self):
        from situasi import Situation
        ui = Situation()
        sample = self.samples[0]
        sample.owner = 0
        self.assertIn("PEGANG BOLA",ui.update(read(self.p,10.),10.).title)
        sample.seen = False
        self.assertNotIn("PEGANG BOLA",ui.update(read(self.p,10.1),10.1).title)
        sample.seen,sample.owner,sample.reason = True,-1,"Diperebutkan"
        self.assertEqual(ui.update(read(self.p,10.2),10.2).title,"BOLA DIPEREBUTKAN")

    def test_one_touch_or_a_hidden_ball_is_an_estimate(self):
        sample = self.samples[0]
        sample.likely = 1
        shown = read(self.p,10.)
        self.assertEqual((shown.title,shown.level,shown.team),("PERKIRAAN BIRU PEGANG BOLA","mungkin",1))
        self.assertIn("satu sentuhan",shown.detail)
        sample.seen = False
        self.assertIn("tertutup",read(self.p,10.).detail)
        self.assertNotIn("PEGANG BOLA",read(self.p,11.).title)      # the picture is too old

    def test_box_entry_depends_on_origin(self):
        self.events.append((9.,"a"))
        self.assertEqual(read(self.p,10.).title,"MERAH MENYERANG")
        self.kind = "sendiri"
        self.assertNotIn("PEGANG BOLA",read(self.p,10.).title)
        self.samples[0].owner = 1
        self.assertEqual(read(self.p,10.).title,"BIRU PEGANG BOLA DI BELAKANG")

    def test_unconfirmed_direction_is_never_certain(self):
        self.p.tracker.orientation.confirmed = False
        self.samples[0].owner,self.samples[0].absolute = 0,90.
        self.assertEqual(read(self.p,10.).title,"KEMUNGKINAN MERAH MENYERANG")

    def test_pause_and_close_up(self):
        self.p.quality = deque([(10.,False,False,False,"")])
        self.assertEqual(read(self.p,10.).title,"PERMAINAN TIDAK TERLIHAT")
        self.p.paused = "Dugaan replay"
        self.assertEqual(read(self.p,10.).title,"JEDA")

    def test_headline_does_not_flicker(self):
        s = Situation()
        a,b = Reading("serang","A","",0),Reading("tenang","B","",None)
        s.update(a,0.)
        self.assertEqual(s.update(b,1.).title,"A")
        self.assertEqual(s.update(a,1.3).title,"A")
        self.assertEqual(s.update(b,2.).title,"A")
        self.assertEqual(s.update(b,3.6).title,"B")

    def test_new_control_and_loose_ball_replace_old_attack(self):
        ui = Situation()
        self.samples[0].absolute,self.samples[0].owner = 90.,0
        ui.update(read(self.p,10),10)
        self.samples[0].owner = 1
        self.assertEqual(ui.update(read(self.p,10.1),10.1,immediate=True).team,1)
        self.samples[0].owner,self.samples[0].reason = -1,"Bola bebas"
        self.assertEqual(ui.update(read(self.p,10.2),10.2).title,"BOLA BEBAS")

    def test_openness_sentence(self):
        row = dict(keterbukaan="Terbuka",skor_keterbukaan=72,arah_gerak="Dua arah",
                   tren_keterbukaan="Naik",keyakinan_keterbukaan="Sedang")
        self.assertIn("TERBUKA (72/100)  ·  kedua tim bergantian menyerang, makin terbuka",openness_text(row))
        one = {**row,"arah_gerak":"Satu arah · Kuning"}
        self.assertIn("EVE lebih banyak menyerang",openness_text(one,names={"Kuning":"EVE"}))
        self.assertIn("Kuning lebih banyak menyerang",openness_text(one,names={"Kuning":None}))


if __name__ == "__main__":
    unittest.main()
