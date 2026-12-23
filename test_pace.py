import unittest
from unittest.mock import Mock

from match_patterns import MatchPatterns
from monitor_video import ReportClock, TempoTracker
from pace import SPAN, Pace, pace_text


class PaceTests(unittest.TestCase):
    def words(self,*values):
        pace,words = Pace(),[]
        for value in values:
            pace.add(value)
            words.append(pace.word)
        return words

    def test_word_needs_a_minute_of_play(self):
        self.assertEqual(self.words(70,None,70,70,None,70),["","","","","","CEPAT"])
        self.assertEqual(self.words(55,55,55,55)[-1],"SEDANG")
        self.assertEqual(self.words(40,45,40,45)[-1],"LAMBAT")

    def test_word_does_not_flicker_at_its_limit(self):
        for start,back,word in ((60,57,"CEPAT"),(49,52,"LAMBAT")):
            words = self.words(*[start]*4,*[back]*4)
            self.assertEqual(set(words[3:]),{word})
        self.assertEqual(self.words(*[60]*4,*[45]*4)[-1],"SEDANG")

    def test_old_minutes_and_long_pauses_are_forgotten(self):
        self.assertEqual(self.words(*[70]*8,*[40]*SPAN)[-1],"LAMBAT")
        self.assertEqual(self.words(*[70]*8,*[None]*SPAN)[-1],"")

    def test_text(self):
        pace = Pace()
        self.assertEqual(pace_text(pace.stats()),"TEMPO belum terbaca")
        for _ in range(4):
            pace.add(63.6)
        self.assertEqual(pace_text(pace.stats()),"TEMPO CEPAT (64)")
        self.assertEqual(pace_text({}),"TEMPO belum terbaca")

    def test_report_clock_leaves_out_pauses_and_starts_again_with_a_new_match(self):
        def measured(tempo):
            tempo.interval = lambda end,evidence:evidence.update(jenis_tempo="Permainan") or ("TINGGI",66.)
            return tempo
        clock = ReportClock(MatchPatterns(),measured(TempoTracker()),Mock(),0)
        report = clock.patterns.report_15
        clock.patterns.report_15 = lambda end:{**report(end),"pola":"JEDA" if end<=30 else "SERANGAN"}
        clock.tick(75)
        self.assertEqual(clock.history[0]["tempo_laga"],"")
        clock.tick(90)
        self.assertEqual((clock.history[0]["tempo_laga"],clock.history[0]["angka_tempo_laga"]),("CEPAT",66))
        clock.next_match(measured(TempoTracker()),90)
        clock.tick(105)
        self.assertEqual(clock.history[0]["tempo_laga"],"")


if __name__ == "__main__":
    unittest.main()
