import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from defense_tracker import Attack
from match_memory import FILE, SPARE, MatchMemory, same_match
import ringkasan
from match_patterns import MatchPatterns
from official_stats import OfficialStats, Said
from test_ringkasan import row


def patterns(teams=("Merah","Putih")):
    p = MatchPatterns()
    p.reset(teams)
    return p


def board(names=("GER","BEL"),score=(1,0),clock=3000,seen=100.,order=1):
    return NS(names=names,score=score,_clock_seconds=clock,clock_seen=seen,rates=deque([4.8]),
              team_order=lambda patterns:order)


def play(p,t):
    """One of everything, and two box entries."""
    p.entries.events += [(t,"a"),(t+3,"b")]
    p.entries.origins.update({t:[((t-1,0),(t-.5,0)),0],t+3:[((t+2,1),),1]})
    p.entries.observed.update(a=t)
    p.shots.done.append((t+1,"b",np.float32(12.)))
    p.shots.inferred.append((t+1,"b"))
    p.shots.dangers.append((t,"a",9.))
    p.results.results[t+1,"b"] = "ditangkap"
    p.results.count = 1
    attack = Attack(1,t-4,t-6,[(t-2,0)])
    attack.entered,attack.ended,attack.result,attack.ahead = t,t,"masuk",[(t,3)]
    p.attacks.done.append((t,"a","serangan",attack))
    p.mistakes.losses.append((t,1))
    p.mistakes.free.append((t,0))
    p.headers.done += [(t,0),(t,None)]
    p.corners.done.append((t,"a"))
    p.cuts.done.append((t,1))
    p.duels.done.append((t,1,"rebut"))


def totals(p,now):
    return {**p.entries.stats(now),**p.shots.stats(now),**p.results.stats(now,p.shots.done),
            **p.corners.stats(now),**p.cuts.stats(now),**p.duels.stats(now),**p.attacks.stats(now),**p.mistakes.stats(now),**p.headers.stats(now)}


class MemoryTests(unittest.TestCase):
    """The first run ends at 100 s on its clock; the next starts with another clock."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.time = 5000.
        self.first = patterns()
        play(self.first,50.)
        memory = self.memory()
        self.assertEqual(memory.poll(self.first,board(),100.),"")

    def memory(self):
        return MatchMemory(self.folder,wall=lambda:self.time)

    def restart(self,later=60.,p=None,now=20.,**kind):
        """The program starts again, later seconds after the last save."""
        self.time = 5000.+later
        p = p or patterns()
        memory = self.memory()
        text = memory.poll(p,board(**{"clock":3000+int(4.8*later),"seen":now,**kind}),now)
        return p,memory,text

    def test_counts_continue_after_a_restart(self):
        p,_,text = self.restart()
        self.assertIn("GER - BEL dilanjutkan",text)
        self.assertIn("2 bola masuk kotak, 1 tembakan",text)
        # 60 s later on the wall, so 160 on the old clock is 20 on the new one.
        self.assertEqual(totals(p,20.),totals(self.first,160.))
        self.assertEqual(p.entries.events[0][0],50-140)

    def test_the_first_minute_seen_comes_back_too(self):
        self.first.seen_from = 12.
        for file in self.folder.iterdir():
            file.unlink()       # else it waits for that match to come back first
        self.memory().save(self.first,board(),100.)
        p = patterns()
        p.seen_from = 51.       # read before the old counts returned
        self.assertEqual(self.restart(p=p)[0].seen_from,12.)
        p.reset(p.tracker.teams)
        self.assertIsNone(p.seen_from)

    def test_official_numbers_come_back_too(self):
        first = board()
        first.official = OfficialStats()
        first.official.accept("pojok",Said(3,1,90.,"61"))
        self.memory().poll(self.first,first,100.)
        self.time = 5060.
        again = board(clock=3288,seen=20.)
        again.official = OfficialStats()
        self.assertTrue(self.memory().poll(patterns(),again,20.))
        self.assertEqual(again.official.said,{"pojok":Said(3,1,-50.,"61")})

    def test_recent_windows_keep_their_real_age(self):
        p,_,_ = self.restart(later=10.)
        self.assertEqual(p.entries.stats(20.)["bola_masuk_a_60s"],0 if 60<=10+50 else 1)
        self.assertEqual(p.shots.stats(20.)["tembakan_b_60s"],1)       # 59 s ago
        self.assertEqual(p.shots.stats(20.)["tembakan_b_30s"],0)

    def test_events_since_the_start_are_added(self):
        p = patterns()
        p.shots.done.append((18.,"a",20.))
        p.results.count = 1
        p,_,_ = self.restart(p=p)
        self.assertEqual([k for _,k,_ in p.shots.done],["b","a"])
        # The next shot must still be watched, and the old one not again.
        p.shots.done.append((21.,"a",20.))
        p.results.observe(21.,None,False,p.shots.done,1)
        self.assertEqual(p.results.active[0],(21.,"a"))
        self.assertEqual(p.results.stats(30.,p.shots.done)["tembakan_ditangkap_b_laga"],1)

    def test_teams_recognised_in_the_other_order(self):
        for teams,order in ((("Putih","Merah"),None),(("Putih","Gelap"),-1)):
            with self.subTest(teams):
                p,_,text = self.restart(p=patterns(teams),order=order)
                self.assertTrue(text)
                old,new = totals(self.first,160.),totals(p,20.)
                self.assertEqual(new["tembakan_a_laga"],old["tembakan_b_laga"])
                self.assertEqual(new["tembakan_ditangkap_a_laga"],1)
                self.assertEqual(new["serangan_masuk_b"],1)
                self.assertEqual((new["bola_hilang_belakang_a"],new["lawan_bebas_di_kotak_b"]),(1,1))
                self.assertEqual((new["sundulan_b_laga"],new["sundulan_duel_laga"]),(1,1))
                self.assertEqual(new["bola_masuk_serangan_b_laga"],1)
                self.setUp()

    def test_other_colours_wait_until_the_names_are_known(self):
        p,memory,text = self.restart(p=patterns(("Biru","Gelap")),order=None)
        self.assertEqual((text,p.shots.done),("",[]))
        self.assertTrue(memory.poll(p,board(clock=3300,seen=22.),22.))
        self.assertEqual(len(p.shots.done),1)

    def test_other_colours_told_by_the_players(self):
        """JUV - ATA, 31 December 2026: Putih/Hijau and Putih/Putih became Biru and Putih, and nothing was taken over."""
        home,away = [(10,"SILVA"),(8,"NEVES"),(4,"MAGUIRE")],[(9,"KANE"),(1,"NAVAS"),(3,"PEPE")]
        def seen(p,left,right,t0,count=30):
            for k in range(3*count):
                p.form.observe(t0+k/10,(left[k//count],right[k//count]),1)
        for turned in (False,True):
            with self.subTest(turned):
                self.setUp()
                seen(self.first,home,away,80.)
                memory = self.memory()
                memory.old = None
                memory.poll(self.first,board(),100.)
                p = patterns(("Biru","Gelap"))
                seen(p,*((away,home) if turned else (home,away)),10.,3)
                p,_,text = self.restart(p=p,order=None)
                self.assertEqual(text,"")                   # one second is not enough
                seen(p,*((away,home) if turned else (home,away)),20.)
                self.assertTrue(self.memory().poll(p,board(clock=3300,seen=30.,order=None),30.))
                self.assertEqual(len(p.form.players),6)
                self.assertEqual([k for _,k,_ in p.shots.done],["a" if turned else "b"])

    def test_another_match_starts_from_zero(self):
        for name,kind in dict(teams=dict(names=("INT","ARM")),score=dict(score=(0,0)),
                              earlier=dict(clock=600),too_late=dict(clock=5400)).items():
            with self.subTest(name):
                p,memory,text = self.restart(**kind)
                self.assertEqual((text,p.shots.done),("",[]))
                self.assertIsNotNone(memory.old)        # one reading is not enough
                shown = {"clock":3300,**kind}
                memory.poll(p,board(seen=41.,**shown),41.)
                self.assertIsNone(memory.old)
                self.assertEqual(p.shots.done,[])
                self.setUp()

    def test_a_misread_board_does_not_lose_the_counts(self):
        p,memory,_ = self.restart(score=(0,0))
        self.assertTrue(memory.poll(p,board(clock=3300,seen=24.),24.))
        self.assertEqual(len(p.shots.done),1)

    def test_old_file_stays_until_the_board_is_read(self):
        before = (self.folder/FILE).read_text()
        p,memory,_ = self.restart(names=("",""))
        memory.save(p,board(),30.)
        self.assertEqual((self.folder/FILE).read_text(),before)

    def test_spare_takes_over_after_a_power_failure(self):
        """27 December, 15:47: the computer went off and the file held only zeros."""
        memory = self.memory()
        memory.poll(self.first,board(seen=160.),160.)
        self.assertTrue((self.folder/SPARE).exists())
        size = (self.folder/FILE).stat().st_size
        (self.folder/FILE).write_bytes(bytes(size))
        p,again,text = self.restart()
        self.assertIn("1 tembakan",text)
        self.assertEqual(len(p.shots.done),1)
        # The damaged file did not replace the good spare.
        self.assertEqual(json.loads((self.folder/SPARE).read_text())["version"],1)
        self.assertEqual(json.loads((self.folder/FILE).read_text())["version"],1)
        again.forget()
        self.assertEqual(list(self.folder.iterdir()),[])

    def test_a_second_restart_and_an_unlucky_file(self):
        p,memory,_ = self.restart()
        self.time += 10
        memory.poll(p,board(clock=3340,seen=30.),30.)
        self.time = 5000.
        q,_,text = self.restart(later=120.,now=7.)
        self.assertTrue(text)
        self.assertEqual(len(q.shots.done),1)
        self.assertEqual(json.loads((self.folder/FILE).read_text())["since"],5000)
        for broken in ("","{}","[1]",'{"version":1}'):
            (self.folder/FILE).write_text(broken)
            r = patterns()
            MatchMemory(self.folder).poll(r,board(),20.)
            self.assertEqual(r.shots.done,[])

    def relearn(self,teams=("Merah","Putih"),names=("GER","BEL"),seen=110.,itself=False):
        """Kenali ulang at 105 s, then the teams and the board at 110 s."""
        memory = self.memory()
        memory.forget()
        memory.poll(self.first,board(),100.)
        shown = board()
        shown.names_seen = 100.
        self.time += 5
        memory.recall(self.first,shown,105.,itself)
        self.assertEqual(memory.poll(patterns(()),board(),106.),"")
        p = patterns(teams)
        self.time += 5
        shown = board(names=names,clock=3048,seen=110.)
        shown.names_seen = seen
        return p,memory,shown,memory.poll(p,shown,110.)

    def test_counts_return_after_the_teams_are_recognised_again(self):
        p,_,_,text = self.relearn()
        self.assertIn("2 bola masuk kotak, 1 tembakan",text)
        self.assertEqual(totals(p,110.),totals(self.first,110.))
        p,_,_,text = self.relearn(("Putih","Merah"))
        self.assertTrue(text)
        self.assertEqual(p.shots.done[0][1],"a")

    def test_one_colour_read_wrongly_loses_nothing(self):
        """ASM - LIV, 31 December 2026: the red and white shirts were white in one half and red in the other."""
        p,_,_,text = self.relearn(("Merah","Gelap"),itself=True)
        self.assertIn("1 tembakan",text)
        self.assertEqual(p.shots.done[0][1],"b")
        p,_,_,text = self.relearn(("Gelap","Merah"),itself=True)
        self.assertTrue(text)
        self.assertEqual(p.shots.done[0][1],"a")
        self.assertFalse(self.relearn(("Gelap","Biru"),itself=True)[3])

    def test_the_counts_are_saved_before_a_wrong_colour_clears_them(self):
        p,asked = patterns(),[]
        p.remember = lambda itself:asked.append((itself,len(p.shots.done)))
        play(p,50.)
        p.scene.observe = lambda *_:""
        p.tracker.observe = lambda *_:None
        p.tracker.mismatch = "Putih","Merah"
        p.observe(np.zeros((360,640,3),np.uint8),60.)
        self.assertEqual((asked,p.shots.done),([(True,1)],[]))

    def test_other_colours_or_another_match_do_not_get_them_back(self):
        p,memory,_,text = self.relearn(("Gelap","Merah"))
        self.assertEqual((text,p.shots.done,memory.old),("",[],None))
        p,memory,shown,text = self.relearn(names=("INT","ARM"))
        self.assertEqual((text,p.shots.done),("",[]))
        memory.poll(p,shown,131.)
        self.assertIsNone(memory.old)

    def test_broken_name_is_the_same_match(self):
        self.assertTrue(self.relearn(names=("GE RR","BEL"))[3])
        self.assertFalse(self.relearn(names=("GE RR","ARM"))[3])
        self.assertFalse(self.relearn(names=("RU SS","BEL"))[3])
        for saved,shown,same in ((("PSS","ESP"),("PSG","ESQ"),True),(("GE RR","ESP"),("RUS","ESP"),False)):
            old = dict(names=saved,score=(0,0),clock=3000,clock_at=100.,rate=5.)
            self.assertEqual(same_match(old,shown,(0,0),3050,110.),same)

    def test_names_read_before_the_button_prove_nothing(self):
        p,memory,shown,text = self.relearn(seen=104.)
        self.assertEqual((text,p.shots.done),("",[]))
        shown.names_seen = 111.
        self.assertTrue(memory.poll(p,shown,112.))

    def test_reset_by_the_user_is_final(self):
        _,memory,_ = self.restart()
        memory.forget()
        self.assertFalse((self.folder/FILE).exists())
        self.assertEqual(self.restart()[2],"")

    def test_without_a_log_nothing_is_written(self):
        memory = MatchMemory(None)
        self.assertEqual(memory.poll(self.first,board(),200.),"")
        memory.forget()

    def test_the_clock_must_fit_the_time_in_between(self):
        old = dict(names=("GER","BEL"),score=(1,0),clock=1200,clock_at=0.,rate=4.8)
        def same(seconds,later,**kind):
            return same_match({**old,**kind},("GER","BEL"),(1,0),seconds,later)
        self.assertTrue(same(1200,0))
        self.assertTrue(same(1210,300))             # drinks break
        self.assertTrue(same(2730,400))
        self.assertTrue(same(2705,60,clock=2800))   # second half
        self.assertFalse(same(1500,1500))           # they play again, much later
        self.assertFalse(same(4000,60))
        self.assertFalse(same(1300,31*60))
        self.assertTrue(same_match({**old,"names":("GEB","BEL")},("GER","BEL"),(1,0),1200,0))


class SummaryTests(unittest.TestCase):
    def test_counts_taken_over_are_no_new_moments(self):
        counts = [(0,""),(6,"09:48"),(7,"09:48"),(7,"09:48"),(7,"09:48"),(7,"09:48")]
        rows = [row(i,bola_masuk_serangan_b_laga=str(c),bola_masuk_total_laga=str(c),dilanjutkan_sejak=since)
                for i,(c,since) in enumerate(counts)]
        d = ringkasan.analyse(rows)
        self.assertEqual((d["entries"]["serangan_b"],len(d["moments"])),(7,1))
        self.assertIn("hitungan dilanjutkan sejak 09:48",ringkasan.page(rows))


    def test_counts_that_come_back_are_not_added_twice(self):
        counts = [(3,""),(5,""),(0,""),(0,""),(5,"09:48"),(6,"09:48")]
        fields = "bola_masuk_serangan_b_laga","bola_masuk_total_laga","tembakan_b_laga","tembakan_dekat_b_laga"
        rows = [row(i,dilanjutkan_sejak=since,**dict.fromkeys(fields,str(c))) for i,(c,since) in enumerate(counts)]
        d = ringkasan.analyse(rows)
        self.assertEqual((d["entries"]["serangan_b"],len(d["moments"])),(6,6))
        self.assertEqual(d["shots"][1],[6,6])


if __name__ == "__main__":
    unittest.main()


class SideTests(unittest.TestCase):
    def test_which_colour_has_which_name_is_kept(self):
        """CRO - ENG, 31 December 2026: a goal right after opening again went to the other team."""
        from monitor_video import ScoreTracker
        with tempfile.TemporaryDirectory() as folder:
            def opened(teams):
                b = ScoreTracker()
                b.names,b.score,b._clock_seconds,b.clock_seen = ("CRO","ENG"),(1,1),2700,100.
                return MatchMemory(Path(folder),lambda:5000.),patterns(teams),b
            memory,p,b = opened(("Biru","Putih"))
            b.sides["Putih","Biru"] = 60
            memory.poll(p,b,100.)
            for teams,order in ((("Biru","Putih"),-1),(("Putih","Biru"),1),(("Biru","Merah"),None)):
                memory,p,b = opened(teams)
                self.assertIsNone(b.team_order(p))
                memory.take_over(p,b,100.)
                self.assertEqual(b.team_order(p),order)
