import unittest
from unittest.mock import patch

import cv2
import numpy as np

import scoreboard_reader
from scoreboard_reader import DIGITS, BoardReader, LayoutFinder, digit_patches, with_known


def cell(text,shift=0,width=14):
    """A small, soft score cell like the ones on a live board."""
    big = np.zeros((16*16,width*16),np.uint8)
    (w,h),_ = cv2.getTextSize(text,cv2.FONT_HERSHEY_DUPLEX,6,22)
    cv2.putText(big,text,((big.shape[1]-w)//2+shift*16,(big.shape[0]+h)//2),cv2.FONT_HERSHEY_DUPLEX,6,255,22)
    small = cv2.resize(cv2.GaussianBlur(big,(0,0),8),(width,16),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor((20+small*.8).astype(np.uint8),cv2.COLOR_GRAY2RGB)


class ScoreDigitTests(unittest.TestCase):
    def read(self,*crops):
        reader = BoardReader("")
        for i,crop in enumerate(crops):
            values = reader.read({"skor_1":crop},i*2.)
        return values.get("skor_1")

    def test_model_is_shipped(self):
        self.assertTrue(DIGITS.exists())

    # Grey score cells of 13 x 12 pixels from a real EA FC board. Its 1 and 2 were
    # read as a 9 and an 8 before, so two goals were never written down. A 3 to 5
    # passed for the digit before it, which delayed goals by a minute or more.
    REAL = (
        (0,
         "1d0e0e1311100e0e0e0c100e150d101111121110151513141f101c24192613151417191e101a131f63a5aa9a531a181f"
         "0a1d1e60dad2cbccba4612130c1834a6c84e4f70dd83170d1d132fc0aa2f445ada94150f1f1223a5bf5d637dd2741214"
         "10181f66d4cfcbcab634131714191c66cfccc9c9ab371611121617316caaa39240171114151815151615151614131312"
         "151912171415141619131318"),
        (1,
         "161916161b131b171b14191e191719171325161d14161a1b191617171407110f0f1917221715171a213658480c161a20"
         "151c162268a9d4b842191520151816266cb9eecf49171b1c171818151e81d8c54516181a17161518247ae6ca44171817"
         "171a18121e78e8d0501715191815181717508c803c1915161717151707150e0a101518161b17141809110f0c10181818"
         "121716191a13171718181518"),
        (2,
         "1b1e181b1b1a11171c1b191f1a1b161914151a1816191a1a1b181a1c1f1e201d1b1b191b1a1c1a234d605d6140191b18"
         "1b1c1a38bdd5d6cda1211c19171e2c3c96678d9abc381e170c0e181f336cc6c5ab321d130e14172e72bfc0ae4f1f0f11"
         "19222a45cad28c8d75140c141f242b3f9f9d9d9e872a1d1b191b1d1b121312151016141319191f1b1514131413141416"
         "1e201e1e1b1c1b1b1a1b191a"),
        (3,
         "191e1b1812111110111010111914151a192826210b131813171718163c94b8b0862c0f1e1614152f9ac8c0c3c48c1a14"
         "1714171f55565b6db9831817181216172365d7d8d66716191718152364655a6ec29b0f191615172997d3adbcc7761a16"
         "13171a2793cdb2b7c2741715171615183796a6a06e2b1619161418191617181316171712181614131614171814171518"
         "161914191818131915171614"),
        (4,
         "191816141613111410131d151411151410141618220e1b131111131008174f5f853c1c191514141a254cced1d44b181e"
         "1514181a42a7cfd0d8571a2515171729a1c989a1df6d15091a1b163dd5e2edf2eaa5441317191c204c4b7083d3541f16"
         "1b181a2447496d7fd1511f141a191817131c405584401e151a1d1d1a1d1a1d171e1b1b1a1c191b191c1b1a1d1b191917"
         "1c1b1b1f151c16151a1c1d1b"),
        (5,
         "1b1a161311100f100f121217181a1b1e1f25221e17230f121c1a141b45a0a4a4952e121414181b2476dbb7b7982f0c15"
         "1916182380bca09c80280f181a13172a71b2a5b3cb8a222718161a21565e3e4eb0ac24151819142e9bd6c0c3ca801e09"
         "17181b2698cfc1c4c6781d0b1916151b358ba9a26b2811181717161a1818191518191818171717141616181515161816"
         "1519171a191817191b171917"),
    )

    def test_real_small_digits(self):
        with patch.object(scoreboard_reader,"read_text",return_value=""):
            for digit,data in self.REAL:
                grey = np.frombuffer(bytes.fromhex(data),np.uint8).reshape(13,12)
                crop = cv2.cvtColor(grey,cv2.COLOR_GRAY2RGB)
                self.assertEqual(self.read(crop,crop),digit)

    def test_known_score_settles_a_doubt(self):
        chances = np.full(10,.005)
        chances[[2,8]] = .44,.52
        self.assertEqual(with_known(chances,1).argmax(),2)
        self.assertGreater(with_known(chances,1)[2],.8)
        self.assertEqual(with_known(chances,None).argmax(),8)
        self.assertEqual(with_known(chances,7).argmax(),8)

    def test_known_score_does_not_invent_or_hide_a_digit(self):
        clear = np.full(10,.001)
        clear[5] = .991
        self.assertGreater(with_known(clear,0)[5],.8)       # the board of another match
        vague = np.full(10,.1)
        np.testing.assert_array_equal(with_known(vague,0),vague)
        chances = np.full(10,.04)
        chances[8] = .64
        reader = BoardReader("")
        with (patch.object(scoreboard_reader,"digit_chances",return_value=chances),
              patch.object(scoreboard_reader,"read_text",return_value="")):
            for now in (0,2):
                self.assertNotIn("skor_1",reader.read({"skor_1":cell("8")},now,score=(0,0)))

    def test_digits_without_ocr(self):
        with patch.object(scoreboard_reader,"read_text",return_value="1"):
            for digit in "0123456789":
                got = self.read(cell(digit),cell(digit))
                self.assertIn(got,(int(digit),None),digit)
            for digit in "01237":
                self.assertEqual(self.read(cell(digit),cell(digit)),int(digit))

    def test_one_reading_is_not_enough(self):
        self.assertIsNone(self.read(cell("2")))
        self.assertIsNone(self.read(cell("2"),cell("3")))

    def test_digit_cut_by_the_edge_is_not_read(self):
        for shift in (-5,5):
            self.assertIsNone(digit_patches(cell("0",shift)))
            self.assertIsNone(self.read(cell("0",shift),cell("0",shift)))

    def test_empty_cell_and_flat_picture(self):
        self.assertIsNone(digit_patches(np.full((16,14,3),30,np.uint8)))

    def test_two_digits(self):
        self.assertEqual(self.read(cell("10",width=26),cell("10",width=26)),10)

    def test_doubtful_shape_needs_ocr_to_agree(self):
        chances = np.full(10,.04)
        chances[3] = .64
        with patch.object(scoreboard_reader,"digit_chances",return_value=chances):
            for text,want in (("3",3),("8",None),("",None)):
                with patch.object(scoreboard_reader,"read_text",return_value=text):
                    self.assertEqual(self.read(cell("3"),cell("3")),want)


class ClearDigitTests(unittest.TestCase):
    def first(self,value,sure,score):
        reader = BoardReader("")
        with patch.object(reader,"read_score",return_value=(value,sure)):
            return reader.read({"skor_1":np.zeros((13,12,3),np.uint8)},1.,score=score).get("skor_1")

    def test_one_clear_reading_is_enough_for_the_score_or_one_goal_more(self):
        self.assertEqual(self.first(2,.995,(1,0)),2)
        self.assertEqual(self.first(1,.995,(1,0)),1)

    def test_other_readings_still_need_a_second_one(self):
        for value,sure,score in ((2,.95,(1,0)),(3,.995,(1,0)),(0,.995,(1,0)),(2,.995,None)):
            with self.subTest((value,sure,score)):
                self.assertIsNone(self.first(value,sure,score))


class TrustedBoardTests(unittest.TestCase):
    BOARD = {"nama_1":"POL","nama_2":"NOR","skor_1":0,"skor_2":1}

    def finder(self):
        finder = LayoutFinder()
        finder.name,finder.lock = "bertingkat",finder.profiles["bertingkat"]
        for clock in ("77:10","77:20"):
            finder.accept({"menit":clock,**self.BOARD})
        for _ in range(8):
            finder.accept({})
        self.assertIsNone(finder.name)
        finder.name = "bertingkat"
        return finder

    def test_same_names_are_trusted_without_the_clock(self):
        self.assertEqual(self.finder().accept(dict(self.BOARD))["skor_2"],1)

    def test_other_or_missing_names_still_need_the_clock(self):
        for names in (("GER","NOR"),("POL",None),("","")):
            values = {**self.BOARD,"nama_1":names[0],"nama_2":names[1]}
            self.assertNotIn("skor_2",self.finder().accept(values))

    def test_a_new_finder_knows_no_names(self):
        finder = LayoutFinder()
        finder.name = "bertingkat"
        self.assertNotIn("skor_2",finder.accept({"menit":"10:00",**self.BOARD}))


if __name__ == "__main__":
    unittest.main()
