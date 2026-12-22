import unittest
from unittest.mock import patch

import cv2
import numpy as np

import scoreboard_reader
from scoreboard_reader import DIGITS, BoardReader, digit_patches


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


if __name__ == "__main__":
    unittest.main()
