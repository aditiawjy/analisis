import csv
import tempfile
import unittest
from pathlib import Path

import uji_tanda as U
from cek_peluang import between
from player_form import PlayerForm


def reports(score=lambda minute:(0,0),shots=(0,0),good=("",""),bad=("",""),start=20,end=60,swapped=False,names=("SWE","POR"),laga="1"):
    """One report per match minute; everything is given in the order of the names."""
    rows = []
    for minute in range(start,end+1):
        a,b = (1,0) if swapped else (0,1)
        rows.append(dict(laga=laga,menit=f"{minute}:00",skor="-".join(map(str,score(minute))),nama_1=names[0],nama_2=names[1],
                         tim_a=names[a],tim_b=names[b],pemetaan_tim="Sisi lapangan",
                         tembakan_a_laga=shots[a],tembakan_b_laga=shots[b],tepat_terbanyak_a=good[a],tepat_terbanyak_b=good[b],
                         salah_terbanyak_a=bad[a],salah_terbanyak_b=bad[b],pemain_naik_15m_a=""))
    return rows


class SignTests(unittest.TestCase):
    def found(self,*matches):
        matches = [m for rows in matches for m in U.moments([dict(r) for r in rows])]
        for m in (m for match in matches for m in match):
            m["log"] = "x"
        return U.collect(matches),matches

    def results(self,*matches):
        return [(r["tanda"],r["tim"],r["jadi_gol"]) for r in self.found(*matches)[0]]

    def test_every_sign_once_and_for_the_right_team(self):
        for swapped in (False,True):
            rows = reports(lambda m:(0,int(m>=30)),shots=(1,7),good=("","C. RONALDO (7) 4"),bad=("K. OLSSON (20) 3",""),swapped=swapped)
            self.assertEqual(self.results(rows),[(s,"POR","ya") for s in "ABCD"])

    def test_the_goal_has_to_fall_within_the_window(self):
        for minute,result in ((34,"ya"),(36,"tidak"),(21,"tidak")):     # the last may be the shot that made the sign
            self.assertEqual(self.results(reports(lambda m:(int(m>=minute),0),shots=(6,0))),[("D","SWE",result)])

    def test_a_score_read_wrong_once_is_no_goal(self):
        self.assertEqual(self.results(reports(lambda m:(int(m==30),0),shots=(6,0))),[("D","SWE","tidak")])

    def test_unknown_when_the_window_was_not_seen_to_the_end(self):
        unknown = [("D","SWE","tidak diketahui")]
        self.assertEqual(self.results(reports(shots=(6,0),end=30)),unknown)
        self.assertEqual(self.results(reports(lambda m:(int(m>=26),0),shots=(6,0),end=30)),unknown)    # or only the goals would be counted

    def test_signs_near_the_end(self):
        goal = lambda m:(int(m>=88),0)
        self.assertEqual(self.results(reports(goal,shots=(6,0),start=78,end=92)),[("D","SWE","ya")])
        self.assertEqual(self.results(reports(shots=(6,0),start=78,end=92)),[("D","SWE","tidak")])
        self.assertEqual(self.results(reports(goal,shots=(6,0),start=82,end=92)),[("D","SWE","tidak diketahui")])

    def test_compared_with_a_like_moment_without_the_sign(self):
        sign = reports(shots=(6,6))
        usual = [reports(lambda m,g=g:(int(g and m>=30),0),names=(f"A{g}",f"B{g}")) for g in (0,1)]
        rows = self.found(sign,*usual)[0]
        self.assertEqual([r["pembanding_pct"] for r in rows],[25,25])       # one of four teams scored
        late = reports(start=70,end=90)
        self.assertEqual([r["pembanding_pct"] for r in self.found(sign,late)[0]],["",""])

    def test_older_logs_do_not_count_and_a_match_opened_again_is_one(self):
        with tempfile.TemporaryDirectory() as folder:
            def write(name,rows,old=False):
                rows = [{k:v for k,v in r.items() if not (old and "terbanyak" in k)} for r in rows]
                with (Path(folder)/name).open("w",newline="",encoding="utf-8-sig") as file:
                    writer = csv.DictWriter(file,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            write("analisis_1_15s.csv",reports(shots=(9,0)),old=True)
            self.assertIn("Belum ada data",U.report([],U.matches_in(folder),between))
            write("analisis_2_15s.csv",reports(shots=(6,0),end=30))
            write("analisis_3_15s.csv",reports(lambda m:(int(m>=33),0),shots=(6,0),start=31))
            write("analisis_4_15s.csv",reports(start=1,end=20))         # the same teams once more
            matches = U.matches_in(folder)
            self.assertEqual([len(m) for m in matches],[41,20])
            found = U.collect(matches)
            self.assertEqual([(r["catatan"],r["jadi_gol"]) for r in found],[("analisis_2_15s.csv","ya")])
            U.save(found,Path(folder)/"uji_tanda.csv")
            self.assertEqual(len(U.matches_in(folder)),2)
            text = U.report(found,matches,between)
            self.assertIn("100% (1 dari 1)",text)
            self.assertIn("Belum bisa disimpulkan",text)

    def test_verdict_only_with_enough_goals(self):
        matches = [[dict(score=(0,0)),dict(score=(30,0))]]
        found = [dict(tanda="A",jadi_gol="ya" if i<30 else "tidak",pembanding_pct=20) for i in range(50)]
        self.assertIn("lebih sering",U.report(found,matches,between))
        self.assertNotIn("lebih sering",U.report(found,[[dict(score=(0,0)),dict(score=(29,0))]],between))
        self.assertIn("belum ada beda jelas",U.report([dict(r,pembanding_pct=60) for r in found],matches,between))

    def test_players_with_most_on_target_and_most_mistakes(self):
        form = PlayerForm()
        form.players = [dict(name=(7,"RONALDO"),squad=0),dict(name=(10,"SILVA"),squad=0),dict(name=(20,"OLSSON"),squad=1)]
        form.key,form.name = (lambda squad:"ab"[squad]),(lambda i:form.players[i]["name"][1])
        form.shooters = {(1.,"a"):0,(2.,"a"):0,(3.,"a"):1,(4.,"a"):1,(5.,"a"):1}
        form.losses,form.missed = {(1.,"b"):(2,0),(2.,"b"):(2,None),(3.,"a"):(None,2)},{4.:2}
        results = {(1.,"a"):"gol",(2.,"a"):"ditepis",(3.,"a"):"ditangkap",(4.,"a"):"melenceng",(5.,"a"):"tak_jelas"}
        self.assertEqual(form.most(results),{"tepat_terbanyak_a":"RONALDO (7) 2","tepat_terbanyak_b":"","salah_terbanyak_a":"","salah_terbanyak_b":"OLSSON (20) 3"})


if __name__ == "__main__":
    unittest.main()
