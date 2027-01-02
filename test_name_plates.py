import subprocess
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import name_plates
from name_plates import LAYOUTS, NamePlates, agreed, bar, parse, spelled, spellings


def picture(left="10 SILVA",right="KANE 9",layout="PES",size=(1280,720),noise=0):
    """A pitch with the two plates of a game drawn on it."""
    w,h = size
    rgb = np.full((h,w,3),(75,125,60),np.uint8)
    rng = np.random.default_rng(noise)
    boxes,(top,bottom) = LAYOUTS[layout]
    start,share = {"PES":((.093,.784),.128),"EA":((.055,.777),.163)}[layout]
    colour = (60,230,60) if layout=="PES" else (60,200,190)
    for side,text in enumerate((left,right)):
        if text is None:
            continue
        x0,x1,y0,y1 = boxes[side]
        plate = rgb[round(y0*h):round(y1*h),round(x0*w):round(x1*w)]
        plate[:] = (22,40,24)
        plate[:] = np.clip(plate+rng.normal(0,4,plate.shape),0,255)
        canvas = plate.copy()
        cv2.putText(canvas,text,(4,plate.shape[0]-4),0,.55,(245,245,245),1,cv2.LINE_AA)
        plate[:] = canvas
        rgb[round(top*h):round(bottom*h),round(start[side]*w):round((start[side]+share*.8)*w)] = colour
    return rgb


class Now:
    """A worker that answers at once."""
    def submit(self,call,*args):
        class Job:
            done = staticmethod(lambda:True)
            result = staticmethod(lambda:call(*args))
        return Job()


class PlateTests(unittest.TestCase):
    def test_a_wrong_reading_listed_without_a_number(self):
        """AUS - KOR, 31 December 2026: LUONGO was H. LUONGO as often as M. LUONGO."""
        self.assertEqual(spelled((19,"H. LUONGO")),(19,"M. LUONGO"))
        self.assertEqual(spelled((27,"B. BARKLEY")),(27,"R. BARKLEY"))
        self.assertEqual(spelled((18,"A. REBO")),(18,"A. REBIC"))       # with one

    def test_numbers_and_names(self):
        self.assertEqual(parse("10 SILVA\n",0),(10,"SILVA"))
        self.assertEqual(parse("G. DONNARUMMA 99",1),(99,"G. DONNARUMMA"))
        self.assertEqual(parse("| 7 K. MBAPP\u00c9 .",0),(7,"K. MBAPP\u00c9"))
        self.assertEqual(parse("l0 S1LVA",0),(10,"SILVA"))
        self.assertEqual(parse("DI MARIA III 1",1),(11,"DI MARIA"))       # GER - ARG: not the keeper
        self.assertEqual(parse("1 I SOMMER",0),(1,"I SOMMER"))
        self.assertEqual(parse("S A. REBIC 12",1),(12,"A. REBIC"))
        self.assertEqual(parse("18 A. DI MARIA",0),(18,"A. DI MARIA"))
        self.assertEqual(parse("SAKA7",1),(7,"SAKA"))
        self.assertEqual(parse("CROCOMBE |!",1),(1,"CROCOMBE"))
        self.assertEqual(parse("TER STEGEN |",1),(1,"TER STEGEN"))
        self.assertEqual(parse("SANE 19 |",1),(19,"SANE"))
        self.assertEqual(parse("GREALISH 11",1),(11,"GREALISH"))
        self.assertEqual(parse("10L. MESSI",0),(10,"L. MESSI"))
        for text in ("","SILVA","10","100 SILVA","7 --"):
            self.assertIsNone(parse(text,0))

    def test_the_number_most_readings_agree_on(self):
        self.assertEqual(agreed([(10,"SILVA"),(10,"SILWA"),(70,"SILVA")]),(10,"SILVA"))
        self.assertIsNone(agreed([]))
        self.assertEqual(agreed([(16,"FELIPE"),(16,"FELIPE"),(18,"FELIPE")],[1,1,4]),(18,"FELIPE"))      # the clearest picture

    def test_denmark_brazil_and_names_with_another_number(self):
        """DEN - BRA, 30 December. Without a listed number the reading has to be closer."""
        for read,right in (((3,"THRAGO SILVA"),"THIAGO SILVA"),((13,"OANI ALVES"),"DANI ALVES"),((22,"ROBERTO FIRMENO"),"ROBERTO FIRMINO"),
                           ((23,"P. HEB JERG"),"P. HOJBJERG"),((4,"S.KJAR"),"S. KJAER"),((14,"H. ODALSGAARD"),"H. DALSGAARD"),
                           ((77,"O. ALABA"),"D. ALABA"),((63,"C. ERIKSEM"),"C. ERIKSEN"),((63,"MADOISON"),"MADDISON"),
                           ((63,"FERNANDES"),"FERNANDES"),((63,"FERNANDEZ"),"FERNANDEZ"),((63,"X. ERIKSEN"),"X. ERIKSEN"),((63,"LAND"),"LAND"),
                           ((29,"W. FOFANA"),"W. FOFANA"),((9,"J. ALVAREZ"),"J. ALVAREZ")):
            self.assertEqual(spelled(read),(read[0],right))

    def test_nigeria_and_a_doubled_first_letter(self):
        """ESP - NGA, 30 December: these stood wrong on the screen."""
        for read,right in (((18,"A. WOBI"),"A. IWOBI"),((9,"VV. OSSMHEN"),"V. OSIMHEN"),((13,"S. CHUK WUE ZE"),"S. CHUKWUEZE"),
                           ((20,"CHIDOZE"),"CHIDOZIE"),((5,"W. TROOST-EKONSG"),"W. TROOST-EKONG"),((6,"SCO"),"ISCO"),
                           ((9,"ALVAREZ"),"ALVAREZ"),((9,"L. SUAREZ"),"L. SUAREZ")):
            self.assertEqual(spelled(read),(read[0],right))
        for text,name in (("9 VV. ABCDEF","V. ABCDEF"),("16 DO. ABCDEF","D. ABCDEF"),("27 G6. ABCDEF","G. ABCDEF"),
                          ("8 CH. ABCDEF","CH. ABCDEF"),("4 ST. JUSTE","ST. JUSTE")):
            self.assertEqual(parse(text,0)[1],name)

    def test_a_name_read_nearly_right_gets_its_spelling(self):
        for read,right in (((12,"RENAN LOOI"),"RENAN LODI"),((10,"M RASHFORDO"),"M. RASHFORD"),((10,"L MOORIC"),"L. MODRIC")):
            self.assertEqual(spelled(read),(read[0],right))
        for other in ((10,"SILVA"),(12,"L. MODRIC"),(9,"BAREY"),(9,"HAALAND"),(7,"B. SAKA"),None):
            self.assertEqual(spelled(other),other)
        for read,right in (((20,"GANGELO"),"CANCELO"),((23,"DUIKY"),"DJIKU"),((3,"QOCI"),"ODOI"),
                           ((21,"AOU"),"ADLI"),((17,"BUND"),"BLIND"),((4,"VAN DUK"),"VAN DIJK")):
            self.assertEqual(spelled(read),(read[0],right))     # POR - GHA and NED - MAR, letters of the same shape
        names = [(n,name) for n,all_ in spellings().items() for name in all_]
        self.assertGreater(len(names),70)
        self.assertEqual([spelled(p) for p in names],names)

    def test_the_stamina_bar_tells_whether_a_plate_is_shown(self):
        for layout in LAYOUTS:
            rgb = picture(layout=layout)
            self.assertAlmostEqual(bar(rgb,layout,0),.8,delta=.03)
            self.assertAlmostEqual(bar(rgb,layout,1),.8,delta=.03)
        self.assertIsNone(bar(picture(left=None),"PES",0))
        self.assertIsNone(bar(picture(None,None),"EA",1))

    def test_the_game_is_recognised_by_its_plates(self):
        for layout in LAYOUTS:
            plates = NamePlates()
            for k in range(6):
                plates.observe(picture(layout=layout,noise=k))
            self.assertEqual(plates.layout,layout)

    def test_a_player_is_known_again(self):
        plates = NamePlates()
        for k in range(8):
            plates.observe(picture(noise=k))
        first = list(plates.now)
        plates.observe(picture(left="4 RAMOS",noise=20))
        self.assertNotEqual(plates.now[0],first[0])
        self.assertEqual(plates.now[1],first[1])
        plates.observe(picture(left=None,noise=21))
        self.assertEqual(plates.now,[None,first[1]])
        plates.observe(picture(noise=22))
        self.assertEqual(plates.now,first)

    def test_a_nine_read_as_a_question_mark_is_no_keeper(self):
        for text,side,found in (("M. MOUNT 1?",1,(19,"M. MOUNT")),("K.HAVERTZ 2?\n",1,(29,"K.HAVERTZ")),("1? NICOLAS PEPE",0,(19,"NICOLAS PEPE")),
                                ("4& FABREGAS",0,None),("FABREGAS 4&",1,None),("- GYOKERES 17)",1,(17,"GYOKERES")),("KEPA 1",1,(1,"KEPA"))):
            with self.subTest(text):
                self.assertEqual(parse(text,side),found)

    def test_two_players_with_one_name_are_told_apart(self):
        """MEX-ARG: the keeper MARTINEZ 23 was taken for the striker MARTINEZ 22, so his saves were not counted."""
        for size in ((745,419),(1280,720)):
            plates,found = NamePlates(),[]
            for k,text in enumerate(["22 MARTINEZ"]*8+["23 MARTINEZ"]*3+["22 MARTINEZ"]*2+["23 MARTINEZ"]):
                rgb = picture(None,None,layout="EA",size=(1490,838),noise=k)
                rgb[758:791,80:345] = (22,40,24)
                cv2.putText(rgb,text,(84,785),0,.85,(245,245,245),2,cv2.LINE_AA)
                rgb[746:756,82:290] = (60,200,190)
                plates.layout = "EA"
                plates.observe(cv2.resize(rgb,size,interpolation=cv2.INTER_AREA))
                found.append(plates.now[0])
            self.assertEqual(found,[0]*8+[1]*3+[0]*2+[1])
            plates.known[0][0]["read"] = [(22,"MARTINEZ")]
            self.assertEqual(plates.name(0,0),(22,"MARTINEZ"))
            self.assertIsNone(plates.name(0,1))         # not read yet, and surely not 22
            self.assertIsNone(plates.name(0,1,True))
            # Something bright behind one picture of a plate makes it look new; it never comes back to be read.
            glimpse = dict(plates.known[0][0],read=[],seen=1,digits=plates.known[0][0]["digits"]*.88)
            plates.known[0].append(glimpse)
            self.assertIsNone(plates.name(0,2))
            self.assertEqual(plates.name(0,2,True),(22,"MARTINEZ"))

    def test_each_plate_is_read_a_few_times_only(self):
        plates,calls = NamePlates("tesseract"),[]
        def read(executable,page):
            calls.append(page[:2])
            return "10 SILVA"
        with patch.object(name_plates,"read_plate",read):
            for k in range(90):
                plates.observe(picture(right=None if k>5 else "KANE 9",noise=k))
                plates.poll(Now())
        self.assertEqual(plates.player(0),(10,"SILVA"))
        self.assertLessEqual(len(calls),6)
        self.assertEqual(set(calls),{b"P5"})

    def test_the_badge_of_some_players_is_not_read(self):
        plates,pages = NamePlates("tesseract"),[]
        def read(executable,page):
            size = page.split(b"\n",3)
            w,h = map(int,size[1].split())
            pages.append(np.frombuffer(size[3],np.uint8).reshape(h,w)[40:-40,24:-24])
            return ""
        with patch.object(name_plates,"read_plate",read):
            for k in range(20):
                rgb = picture(right="KANE 9" if k<6 else None,layout="EA",noise=k)
                h,w = rgb.shape[:2]
                rgb[round(.915*h):round(.935*h),round(.213*w):round(.225*w)] = 200
                plates.observe(rgb)
                plates.poll(Now())
        self.assertGreaterEqual(len(pages),2)
        self.assertGreater(pages[-1][:,-pages[-1].shape[1]//9:].min(),200)
        self.assertLess(pages[-1][:,:pages[-1].shape[1]//2].min(),60)

    def test_the_last_digit_is_whole_when_the_video_was_found_a_little_off(self):
        """NED-GER: GNABRY 10 was read as number 1, and so taken for the keeper."""
        for shift in (0,3):
            rgb = picture(None,None,layout="EA",size=(744,419))
            line = 704+shift
            rgb[round(.9*419):round(.947*419),572+shift:line] = (22,40,24)
            rgb[round(.89*419):round(.903*419),578+shift:690] = (60,200,190)
            rgb[round(.88*419):round(.95*419),line:line+2] = 250
            rgb[383:392,line-8:line-2] = 245          # the last digit, six dots wide
            plates = NamePlates()
            plates.layout = "EA"
            for _ in range(3):
                plates.observe(rgb)
            total,count = plates.known[1][0]["light"]
            bright = total/count>200
            self.assertEqual(bright.any(axis=0).sum(),6)
            self.assertFalse(bright.all(axis=0).any())

    def test_tesseract_may_fail(self):
        plates = NamePlates("tesseract")
        with patch.object(name_plates,"read_plate",side_effect=subprocess.TimeoutExpired("tesseract",6)):
            for k in range(12):
                plates.observe(picture(noise=k))
                plates.poll(Now())
        self.assertIsNone(plates.player(0))

    def test_without_tesseract_nothing_is_read(self):
        plates = NamePlates()
        for k in range(12):
            plates.observe(picture(noise=k))
            plates.poll(None)
        self.assertIsNone(plates.player(0))

    def test_liverpool_against_monaco(self):
        """As read on 30 December 2026."""
        from name_plates import spelled
        for read,right in {(29,"O. SWWIBE"):(19,"D. SIDIBE"),(27,"O. SWWIBE"):(19,"D. SIDIBE"),(37,"S. O9OP"):(37,"S. DIOP"),
                           (37,"S. OVOP"):(37,"S. DIOP"),(37,"S. O9O"):(37,"S. DIOP"),(20,"A. DISAS"):(20,"A. DISASI"),
                           (6,"V. VAN OIM"):(4,"V. VAN DIJK"),(32,"B. BADIASHKLE"):(32,"B. BADIASHILE"),
                           (66,"I. MEXAKDER -AANOLD"):(66,"T. ALEXANDER-ARNOLD"),(31,"K. VOLLAND"):(31,"K. VOLLAND")}.items():
            with self.subTest(read):
                self.assertEqual(spelled(read),right)

    def test_arsenal_against_udinese(self):
        """As read on 30 December 2026."""
        from name_plates import spelled
        for read,right in {(50,"ROORIGO BECAD"):(50,"RODRIGO BECAO"),(50,"ROORIGO BECAOD"):(50,"RODRIGO BECAO"),
                           (87,"S. OE MAIO"):(87,"S. DE MAIO"),(15,"K LASAGNA"):(15,"K. LASAGNA"),(7,"S OKAKA"):(7,"S. OKAKA"),
                           (5,"T. OUWEJAN"):(5,"T. OUWEJAN"),(11,"WALACE"):(11,"WALACE"),(12,"WILLIAN"):(12,"WILLIAN")}.items():
            with self.subTest(read):
                self.assertEqual(spelled(read),right)

    def test_argentina_against_serbia(self):
        """As read on 30 December 2026."""
        from name_plates import spelled
        for read,right in {(10,"D. TAD"):(10,"D. TADIC"),(10,"D. TADS"):(10,"D. TADIC"),(17,"F.KOSTH"):(17,"F. KOSTIC"),
                           (17,"F.KOSTHC"):(17,"F. KOSTIC"),(22,"A. LJARE"):(22,"A. LJAJIC"),(22,"A LIARE"):(22,"A. LJAJIC"),
                           (23,"E. ANORADA"):(23,"E. ANDRADA"),(20,"S. MAUNROVIC-SAVIC"):(20,"S. MILINKOVIC-SAVIC"),
                           (8,"M. AMOURA"):(8,"M. ACUNA"),(8,"M. ACURA"):(8,"M. ACUNA"),(18,"M. AMOURA"):(18,"M. AMOURA"),
                           (4,"R. SARAVIA"):(4,"R. SARAVIA"),(16,"N. MILENKOVIC"):(16,"N. MILENKOVIC")}.items():
            with self.subTest(read):
                self.assertEqual(spelled(read),right)

    def test_names_of_saba_in_the_new_year(self):
        """As read from 30 December 2026 to 2 January 2027."""
        from name_plates import spelled
        for read,right in {(20,"BERNARDO SRVWA"):(20,"BERNARDO SILVA"),(13,"F KUDRYASHOV"):(13,"F. KUDRYASHOV"),
                           (15,"ALEXSEY MER ANCHUR"):(15,"ALEKSEY MIRANCHUK"),(17,"ASE NSE"):(11,"ASENSIO"),(5,"P.HBJGJERO"):(5,"P. HOJBJERG"),
                           (35,"MACHLE"):(5,"MAEHLE"),(55,"MACHLE"):(5,"MAEHLE"),(10,"L. MOW"):(10,"L. MODRIC"),(8,"T. RINCOM"):(88,"T. RINCON"),
                           (17,"M. AMOURA"):(19,"M. ACUNA"),(19,"M. AMOURA"):(19,"M. ACUNA"),(9,"M. AMOURA"):(9,"M. AMOURA"),
                           (7,"G. GALE"):(9,"G. BALE"),(4,"OLAS"):(4,"DIAS"),(16,"NAVAS"):(16,"NAVAS"),(7,"HAVERTZ"):(7,"HAVERTZ")}.items():
            with self.subTest(read):
                self.assertEqual(spelled(read),right)

    def test_one_name_with_a_misread_number_is_one_man(self):
        from name_plates import one_man
        for a,b,same in (((14,"CASEMIRO"),(16,"CASEMIRO"),True),((28,"AZPILICUETA"),(24,"AZPILICUETA"),True),
                         ((20,"GUNDOGAN"),(21,"GUNDOGAN"),True),((18,"WENDELL"),(14,"WENDELL"),True),
                         ((4,"TORRES"),(11,"TORRES"),False),((22,"HERNANDEZ"),(21,"HERNANDEZ"),False),
                         ((23,"MARTINEZ"),(22,"MARTINEZ"),False),((14,"CASEMIRO"),(5,"CASEMIRO"),False),((14,"CASEMIRO"),(16,"CASILLAS"),False)):
            with self.subTest(a=a,b=b):
                self.assertEqual(one_man(a,b),same)
                self.assertEqual(one_man(b,a),same)

    def test_liverpool_against_atalanta(self):
        """As read on 31 December 2026; 3 WILALOUM stood in the list beside 5 G. WIJNALDUM."""
        from name_plates import spelled
        for read,right in {(72,"MITEE"):(72,"J. ILICIC"),(72,"MIDST"):(72,"J. ILICIC"),(72,"J. WIS"):(72,"J. ILICIC"),(72,"J. MICEE"):(72,"J. ILICIC"),(2,"RAFAEL TOLGI"):(2,"RAFAEL TOLOI"),
                           (3,"WILALOUM"):(5,"G. WIJNALDUM"),(6,"PALOMINO"):(6,"PALOMINO"),(3,"FABINHO"):(3,"FABINHO")}.items():
            with self.subTest(read):
                self.assertEqual(spelled(read),right)

    def test_a_reading_written_in_the_list_is_no_name(self):
        from name_plates import listed
        self.assertFalse([name for name in listed() if "=" in name or name in ("O. SWWIBE","V. VAN OIM")])


class LostDotTests(unittest.TestCase):
    def test_a_lost_dot_or_space_is_put_back(self):
        """NOR - CRO and AUS - KOR, 31 December 2026."""
        for read,right in (("J KING","J. KING"),("K.AJER","K. AJER"),("M.RYAN","M. RYAN")):
            self.assertEqual(name_plates.spelled((7,read)),(7,right))
        self.assertEqual(name_plates.spelled((23,"SUSZ")),name_plates.spelled((23,"SLI62Z")))

    def test_mata_is_not_morata(self):
        """UDI - GET, 2 January 2027."""
        from player_form import listed_position
        for read,right in (((7,"MATA"),(7,"MATA")),((7,"MORATA"),(7,"MORATA")),((7,"MATA I"),(7,"MATA")),
                           ((17,"GLIVERA"),(17,"OLIVERA")),((22,"T. AR SLAM"),(22,"T. ARSLAN")),
                           ((5,"A. SEMENYO"),(5,"A. SEMENOV")),((20,"A. LONG"),(20,"A. IONOV")),      # RUS - BEL
                           ((24,"A. SEMENYO"),(24,"A. SEMENYO")),((4,"A. LONG"),(4,"A. LONG"))):
            self.assertEqual(name_plates.spelled(read),right)
        self.assertEqual([listed_position(p) for p in ((7,"MATA"),(2,"DJENE"),(22,"HERNANDEZ"),(13,"DAVID SORIA"))],["d","b","b","k"])


if __name__ == "__main__":
    unittest.main()
