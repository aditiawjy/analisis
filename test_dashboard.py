import tkinter as tk
import unittest
from collections import deque

from dashboard import Dashboard, form_text


class ReportTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        details = tk.Toplevel(self.root)
        details.withdraw()
        self.board = Dashboard(self.root,dict(left=0,top=0,width=802,height=454),details)
        self.root.withdraw()

    def test_defense_panel(self):
        from match_patterns import MatchPatterns
        board = self.board
        board.patterns = MatchPatterns()
        board.show_defense()
        board.patterns.exposures.samples.extend([(1,1),(2,1)])
        board.patterns.exposures.events.append((2,1,"bebas"))
        board.update_defense(35)
        self.assertEqual(board.def_cells[1,60][0].cget("text"),"1")
        self.assertEqual(board.def_cells[1,30][0].cget("text"),"\u2014")
        board.def_panel.withdraw()

    def test_window_with_all_players(self):
        from match_patterns import MatchPatterns
        board = self.board
        p = board.patterns = MatchPatterns()
        p.reset(("Merah","Putih"))
        board.names = {"Merah":"NED","Putih":"ENG"}
        board.show_players()
        self.assertIn("belum terbaca",board.list_note.cget("text"))
        p.form.votes = [[300,0],[0,300]]
        silva,kane = p.form.index((40,"SILVA"),0),p.form.index((9,"KANE"),1)       # several SILVAs; the list has 10, not 40
        p.form.players[silva].update(sentuhan=20,gol=1)
        p.form.players[kane].update(sentuhan=3)
        p.form.shown = [silva,None]
        board.update_players()
        texts = [[cell.cget("text") for cell in board.list_cells[i][0]] for i in range(2)]
        self.assertEqual(texts,[["▸ 40 SILVA","(–)","7,5","1 gol",""],["  9 KANE","(d)","—","baru sebentar terlihat",""]])
        board.latest = dict(menit="60:00",skor="1-0",nama_1="NED",nama_2="ENG",tim_a="NED",tembakan_a_laga=4,tembakan_b_laga=4)
        board.update_players()
        self.assertEqual([board.list_cells[i][0][4].cget("text") for i in range(2)],["GOL 4%","GOL 8%"])
        self.assertEqual([name.cget("text") for name in board.list_names],["NED   rata-rata 7,5","ENG"])
        self.assertEqual(board.list_cells[0][1][0].cget("text"),"")
        shown = []
        for _ in range(4):
            board.move_player(board.list_cells[1][0][1])
            shown.append(board.list_cells[1][0][1].cget("text"))
        self.assertEqual(shown,["(b)","(t)","(d)","(d)"])      # the last is what the program thinks
        board.move_player(board.list_cells[1][5][1])            # nobody there
        p.reset(("Merah","Putih"))              # the next match
        board.update_players()
        self.assertEqual(board.list_cells[0][0][0].cget("text"),"")
        board.list_panel.withdraw()

    def test_goal_signal_above_the_players(self):
        from match_patterns import MatchPatterns
        board = self.board
        board.patterns = MatchPatterns()
        row = dict(menit="66:00",skor="0-1",laga="1",pola="POSSESSION",tim_a="LEI",tim_b="ARS",tembakan_a_laga="4",tembakan_b_laga="6",
                   pertahanan_a_laga="RAPUH",indeks_tempo="60")
        board.show_signal()                 # the window was never opened
        board.reports = [row]
        board.show_players()
        self.assertTrue(board.list_signal.cget("text").startswith("SINYAL GOL TERPENUHI   \u00b7   4 DARI 4 TANDA"))
        self.assertIn("\u2713 tembakan LEI 4, ARS 6",board.list_signs.cget("text"))
        board.reports = [dict(row,tembakan_b_laga="2",indeks_tempo="40")]
        board.update_players()
        self.assertTrue(board.list_signal.cget("text").startswith("SINYAL GOL BELUM ADA   \u00b7   2 DARI 4 TANDA"))
        self.assertIn("\u2717 tembakan LEI 4, ARS 2 (perlu 6)",board.list_signs.cget("text"))
        board.blocked = True
        board.reports = [row]
        board.show_signal()
        self.assertIn("menunggu",board.list_signal.cget("text"))
        board.list_panel.withdraw()

    def test_reports_from_the_clock_are_shown(self):
        # ReportClock keeps its reports in a deque, newest first.
        history = deque(maxlen=4)
        for i in range(6):
            history.appendleft(dict(waktu=f"10:00:{i:02d}",kesimpulan=f"Laporan ke-{i}.",keyakinan="SEDANG"))
            self.board.show_report(history,9,"60 d | x\nKesimpulan menit | Jeda 0/4" if i>=3 else "")
        self.assertIn("Laporan ke-5.",self.board.hint.cget("text"))
        older = self.board.stats.cget("text")
        self.assertIn("Kesimpulan menit",older)
        self.assertIn("Laporan ke-4.",older)
        self.assertNotIn("Laporan ke-5.",older)

    def test_blinks_only_while_a_goal_may_be_coming(self):
        from match_patterns import MatchPatterns
        from dashboard import ALERT, CARD
        board = self.board
        p = board.patterns = MatchPatterns()
        p.reset(("Merah","Putih"))
        p.tracker.orientation.confirmed = True
        board.names = {"Merah":"NOR","Putih":"ARG"}
        def colour(now):
            board.sync_play(now)
            return board.card.cget("bg")
        self.assertEqual(colour(9),CARD)
        p.weak.told = 10.,1,5.
        self.assertEqual([colour(10+i/4) for i in range(5)],[ALERT,CARD]*2+[ALERT])
        self.assertEqual(board.now_title.cget("text"),"BAHAYA!  ARG MENGANCAM")
        colour(12.4)
        self.assertEqual(colour(16),ALERT)              # seen until 12.5 at the latest, and four seconds more
        self.assertEqual(colour(17),CARD)
        self.assertNotIn("MENGANCAM",board.now_title.cget("text"))
        # A weak keeper is a signal too, but not a danger of this moment.
        p.weak.news = 20.,0,"kiper","2 gol dari 2 tembakan ke kiper"
        self.assertEqual([colour(20+i/4) for i in range(3)],[CARD]*3)
        # The defenders have the ball: it stops, and stays so while nobody is read on it.
        p.weak.race = 30.,1,0
        self.assertEqual(colour(30),ALERT)
        for t in (30.2,30.4):
            p.weak.follow_ball(t,-1,0,False)
        self.assertEqual([colour(30.5+i/4) for i in range(12)],[CARD]*12)
        p.weak.through = 40.,0,1
        self.assertEqual(colour(40),ALERT)
        self.assertEqual(board.now_title.cget("text"),"BAHAYA!  NOR MENGANCAM")
        p.paused = "Dugaan replay"
        self.assertEqual(colour(40.5),CARD)
        p.paused = ""
        self.assertEqual(colour(41),ALERT)
        board.show_problem("VIDEO TIDAK BISA DIBACA","")
        self.assertEqual(board.card.cget("bg"),CARD)

    def test_the_window_grows_with_the_text(self):
        """Nine lines under the table left the video a strip 100 dots high."""
        from unittest.mock import patch
        root,board = self.root,self.board
        def height(lines,size=(760,763),screen=1080,y=34):
            board.placed = 760,763
            board.form.config(text="\n".join("x"*lines))
            root.update_idletasks()
            with (patch.object(root,"winfo_viewable",return_value=1),patch.object(root,"state",return_value="normal"),
                  patch.object(root,"winfo_width",return_value=size[0]),patch.object(root,"winfo_height",return_value=size[1]),
                  patch.object(root,"winfo_screenheight",return_value=screen),patch.object(root,"winfo_y",return_value=y),
                  patch.object(root,"geometry") as place):
                board.make_room()
            return int(place.call_args[0][0].split("x")[1]) if place.called else None
        self.assertEqual(height(9,screen=2000)-height(1,screen=2000),8*17)              # every line gets its own room
        self.assertEqual(height(30),1080-70-34)                 # but the window stays on the screen
        self.assertIsNone(height(9,size=(760,700)))             # the user chose this size
        self.assertIsNone(height(9,screen=800))                 # no room left

    def test_compact_monitor(self):
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        self.board.patterns = MatchPatterns()
        self.board.blocked = True
        with patch.object(self.root,"winfo_height",return_value=826):
            self.board.refresh(None,5)
        self.assertTrue(self.board.compact)
        self.board.show_report([dict(tempo_laga="SEDANG",angka_tempo_laga=56)],14)
        self.assertEqual(self.board.pace.cget("text"),"TEMPO SEDANG (56)")
        self.board.engine.config(text="Kamera 15/20 · Bola tidak terlihat")
        self.root.update_idletasks()
        self.assertLess(self.board.engine.master.winfo_reqwidth(),736)

    def show(self,teams=("Oranye","Putih"),details=False,names=None):
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        if not hasattr(self.board,"patterns"):
            self.board.patterns = MatchPatterns()
            self.board.patterns.reset(teams)
        self.board.names = names or {}
        with patch.object(self.board.details,"winfo_viewable",return_value=details):
            self.board.update_numbers(100)
            self.board.update_counts(None)
        return [[cell.cget("text") for cell in cells] for cells in self.board.rows]

    def test_numbers_of_the_game_itself_go_first(self):
        """They count for the time before them; what was seen afterwards is added."""
        from official_stats import OfficialStats, Said
        self.show()
        p = self.board.patterns
        p.shots.done += [(10,"a",12.),(20,"b",12.),(60,"b",12.),(70,"a",12.)]
        p.results.results.update({(10,"a"):"ditangkap",(60,"b"):"ditepis"})
        p.corners.done += [(12,"a"),(45,"a"),(80,"b")]
        own = [[row[2],row[6]] for row in self.show()]
        self.assertEqual(own,[["2 (1)","2"],["2 (1)","1"]])
        self.assertFalse(self.board.said.winfo_manager())
        official = self.board.official = OfficialStats()
        for name,pair in (("tembakan",(6,3)),("tepat",(4,1)),("pojok",(5,2))):
            official.accept(name,Said(*pair,40.,"58"))
        self.assertEqual([[row[2],row[6]] for row in self.show()],own)         # which team is which is not known yet
        self.assertTrue(self.board.said.winfo_manager())
        self.board.order,self.board.board_names = 1,("NED","POL")
        self.assertEqual([[row[2],row[6]] for row in self.show()],[["7 (4)","5"],["4 (2)","3"]])
        self.assertEqual(self.board.said.cget("text"),"Angka resmi gim (NED - POL):  tembakan 6 - 3 (58')  ·  tepat 4 - 1 (58')  ·  pojok 5 - 2 (58')")
        self.show(details=True)
        self.assertIn("sepak pojok 5 - 2 (menit 58)",self.board.full.cget("text"))
        self.board.order = -1
        self.assertEqual([[row[2],row[6]] for row in self.show()],[["4 (1)","2"],["7 (5)","6"]])
        official.forget()
        self.assertEqual([[row[2],row[6]] for row in self.show()],own)
        self.assertFalse(self.board.said.winfo_manager())

    def test_shots_on_target_are_never_more_than_all_shots(self):
        from official_stats import OfficialStats, Said
        self.show()
        p = self.board.patterns
        p.shots.done += [(t,"a",12.) for t in (10,20,30)]
        p.results.results.update({(t,"a"):"ditangkap" for t in (10,20,30)})
        self.board.official,self.board.order = OfficialStats(),1
        self.board.official.accept("tembakan",Said(2,1,40.,""))
        self.assertEqual([row[2] for row in self.show()],["2 (2)","1 (0)"])
        self.board.official.forget()
        self.board.official.accept("tepat",Said(5,1,40.,""))
        self.assertEqual([row[2] for row in self.show()],["5 (5)","1 (1)"])

    def test_interceptions_have_their_own_column(self):
        self.show()
        self.board.patterns.cuts.done += [(50.,1),(60.,1),(70.,0)]
        self.assertEqual([title.cget("text") for title in self.board.titles][3],"Interception")
        self.assertEqual([row[3] for row in self.show()],["1","2"])
        self.board.patterns.cuts.lost += [(50.,0),(80.,0),(90.,1)]
        self.assertEqual([row[4] for row in self.show()],["3","2"])     # by the interceptions and otherwise
        self.show(names={"Oranye":"AUS"},details=True)
        self.assertIn("(hanya yang terlihat jelas):  AUS 1,  Putih 2",self.board.full.cget("text"))

    def test_a_defender_who_stops_attackers_is_named(self):
        self.show()
        p = self.board.patterns
        i = p.form.index((23,"GALLARDO"),1)
        p.form.votes = [[300,0],[0,300]]
        p.duels.done += [(50.,1,"rebut"),(60.,1,"mundur")]
        p.form.stops.update({(50.,"b"):i,(60.,"b"):i})
        self.board.form_at = -9.        # written anew every two seconds only
        self.show(names={"Putih":"MEX"},details=True)
        self.assertIn("BEK JAGO:  MEX GALLARDO mematikan penyerang 2x",self.board.form.cget("text"))
        self.assertIn("dimatikan bek (hanya yang terlihat jelas):  Oranye 0,  MEX 2",self.board.full.cget("text"))
        self.assertIn("MEX: GALLARDO (23) 2",self.board.full.cget("text"))

    def test_short_table_under_the_video(self):
        self.assertEqual(self.show()[0],["Oranye →","—","0","0","0","0 / 0","0"])
        p = self.board.patterns
        for t in (20,60,90):
            p.entries.events.append((t,"a"))
            p.entries.origins[t] = [(),0]
        p.entries.observed["a"] = p.entries.observed["b"] = 99
        p.shots.done.append((90,"b",12.))
        from unittest.mock import patch
        with patch.object(p.entries,"origin",return_value="serangan"):
            ours,theirs = self.show(names={"Oranye":"NED","Putih":"ENG"})
            self.assertEqual(ours[:3],["Oranye (NED) →","3 dari 3","0"])
            self.assertEqual(theirs[:3],["Putih (ENG) ←","0","1 (0)"])
            self.assertEqual(self.board.note.cget("text"),"Terakhir masuk kotak: NED, 10 detik lalu (serangan)")

    def test_catches_belong_to_the_keeper_of_the_other_team(self):
        self.show()
        p = self.board.patterns
        for t,key,kind in ((80,"b","ditangkap"),(85,"b","ditangkap"),(90,"b","ditepis"),(95,"a","melenceng")):
            p.shots.done.append((t,key,12.))
            p.results.results[t,key] = kind
        self.assertEqual([row[5] for row in self.show()],["2 / 1","0 / 0"])
        self.assertEqual([row[2] for row in self.show()],["1 (0)","3 (3)"])     # on target in brackets

    def test_players_in_form_stand_under_the_table(self):
        self.show()
        self.assertIn("PEMAIN BAGUS:  belum ada yang menonjol",self.board.form.cget("text"))
        did = dict.fromkeys(("gol","tepat","tembakan","operan","rebut","hilang","tahan","kebobolan","gagal"),0)
        found = {"a":([(8.4,"a","SILVA",{**did,"gol":2})],[]),"b":([],[(5.,"b","KANE",{**did,"hilang":4})])}
        names = {"a":"NED","b":"ENG"}
        self.assertEqual(form_text(found,names),"PEMAIN BAGUS:  NED SILVA 8,4 (2 gol)\n"
                         "PEMAIN KURANG:  ENG KANE 5,0 (4 kehilangan bola)")
        self.assertEqual(form_text(found,names,True),"PEMAIN BAGUS:  NED SILVA 8,4\nPEMAIN KURANG:  ENG KANE 5,0")

    def test_players_without_the_ball_in_the_box(self):
        from unittest.mock import patch
        self.show()
        seen = dict(di_kotak=3,bek_lawan=4,tanpa_bola_di_kotak=2,minimal_tanpa_bola=2,pemain_masuk=1,
                    masuk_tanpa_bola=1,masuk_tidak_pasti=0)
        stats = {f"{k}_{team}":v if team=="a" else "" for k,v in seen.items() for team in "ab"}
        with patch.object(self.board.patterns.boxes,"stats",return_value=stats):
            def inside():
                self.show(details=True)
                return self.board.full.cget("text")
            self.assertIn("Oranye 3 (2 tanpa bola, 4 bek)   |   Putih belum terlihat",inside())
            stats["minimal_tanpa_bola_a"] = 1
            self.assertIn("Oranye 3 (≥1 tanpa bola, 4 bek)",inside())

    def test_everything_else_is_in_the_detail_window(self):
        self.show()
        self.assertEqual(self.board.full.cget("text"),"")
        self.show(details=True)
        full = self.board.full.cget("text")
        for text in ("Bola melewati garis bek","Bek dilewati (giring)","Garis ditembus umpan",
                     "Tembakan tembus pertahanan","Kotak sendiri","Masuk tanpa bola","Tembus ke kotak lawan",
                     "Gabungan","Pemain masuk kotak","Lari maju"):
            self.assertIn(text,full)

    def test_defense_always_directly_under_preview(self):
        self.show()
        below = self.root.pack_slaves()
        self.assertEqual(below[-2:],[self.board.def_strip,self.board.preview])
        self.assertEqual(self.board.def_strip.pack_info()["side"],"bottom")
        for seconds in (30,60):
            line = self.board.def_lines[seconds]
            self.assertIn(f"Bek {seconds} d",line.cget("text"))
            self.assertIn("Data kurang",line.cget("text"))
        self.assertIsNone(getattr(self.board,"def_panel",None))

    def test_warning_visible_without_popup(self):
        self.show()
        p = self.board.patterns
        p.exposures.samples.extend([(1,1),(2,1),(40,1),(41,1)])
        p.exposures.breaches.extend([(2,1,1,"bebas"),(40,1,2,"ruang")])
        self.board.update_numbers(42)
        self.assertIn("MUDAH DITEMBUS (2x)",self.board.def_lines[60].cget("text"))
        self.assertIn("Ada celah",self.board.def_lines[30].cget("text"))
        for line in self.board.def_lines.values():
            self.assertIn("keyakinan rendah",line.cget("text"))
        self.assertNotIn("MUDAH DITEMBUS",self.board.form.cget("text"))

    def test_table_fits_the_narrowest_window(self):
        self.show()
        self.board.patterns.possession.our_direction = 1
        for row in self.show(names={"Oranye":"NED","Putih":"ENG"}):
            self.assertIn("(",row[0])
        for cells in self.board.rows:
            cells[3].config(text="≥2 dari 3")
        self.root.update_idletasks()
        self.assertLess(self.board.rows[0][0].master.winfo_reqwidth(),700)
        self.board.fit_titles(528)
        self.root.update_idletasks()
        self.assertLess(self.board.rows[0][0].master.winfo_reqwidth(),528)

    def test_note_warns_while_teams_or_direction_are_unknown(self):
        self.show()
        self.board.patterns.tracker.orientation.manual = False
        self.board.patterns.tracker.orientation.conflict = True
        self.show()
        self.assertIn("belum pasti",self.board.note.cget("text"))
        self.board.patterns.reset()
        self.show()
        self.assertIn("Atur tim",self.board.note.cget("text"))

    def test_yolo_recovery_warning(self):
        from match_patterns import MatchPatterns
        from unittest.mock import patch
        p = self.board.patterns = MatchPatterns()
        p.tracker.recovery.enabled = True
        p.tracker.recovery.retry_at = 14
        self.board.blocked = True
        self.board.refresh(None,10)
        self.assertEqual(self.board.warning.cget("fg"),"#ff7777")
        self.assertIn("4 detik",self.board.warning.cget("text"))
        self.assertIn("dijeda",self.board.chance.cget("text"))
        p.tracker.recovery.enabled = False
        with patch.object(self.board.advice,"update",return_value=""):
            self.board.warn(15)
        self.assertFalse(self.board.warning.winfo_manager())

    def test_a_signal_stands_out_and_ends(self):
        from match_patterns import MatchPatterns
        p = self.board.patterns = MatchPatterns()
        p.tracker.teams = "Merah","Putih"
        p.weak.news = 10.,1,"kiper","2 gol dari 3 tembakan ke kiper"
        self.board.refresh(None,11)
        self.assertIn("KIPER Putih LEMAH",self.board.chance.cget("text"))
        marked = self.board.chance.cget("bg")
        self.board.refresh(None,30)
        self.assertIn("TITIK LEMAH",self.board.chance.cget("text"))
        self.assertNotEqual(self.board.chance.cget("bg"),marked)

    def test_empty_history(self):
        self.board.show_report(deque(),15)
        self.assertEqual(self.board.stats.cget("text"),"")


if __name__ == "__main__":
    unittest.main()
