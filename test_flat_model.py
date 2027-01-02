import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

import vision_yolo
from flat_model import CUT, cells, field, fields, flat


class FlatModelTests(unittest.TestCase):
    def test_cells_keep_the_coordinates_of_the_square_model(self):
        centres,strides = cells()
        self.assertEqual((centres.shape,strides.shape),((1,2,5040),(1,5040)))
        x,y = centres[0]*strides[0]
        self.assertEqual((x[0],y[0]),(4,CUT+4))
        self.assertEqual((x[-1],y[-1]),(624,CUT+384-16))

    def test_a_message_is_written_as_it_was_read(self):
        data = field(1,0,300)+field(2,2,b"abc")+field(3,5,b"1234")+field(4,1,b"12345678")
        self.assertEqual(b"".join(field(*part) for part in fields(data)),data)

    def test_another_model_is_refused(self):
        with self.assertRaises(ValueError):
            flat(field(7,2,b""))

    def test_the_light_model_finds_the_same_as_the_square_one(self):
        rng = np.random.default_rng(1)
        rgb = np.full((360,640,3),(60,140,50),np.uint8)
        rgb[150:200,300:320] = rng.integers(0,255,(50,20,3))
        engine = vision_yolo.session()
        self.assertIn("flat",vars(engine))
        square = vision_yolo.persons(rgb,NS(run=engine.run))[0]
        light = vision_yolo.persons(rgb,engine)[0]
        self.assertEqual((square.shape,light.shape),((1,84,8400),(1,84,5040)))
        rows = [k for k in range(8400) if k<6400 and 16<=k//80<64]
        self.assertLess(np.abs(square[0,:2,rows].T-light[0,:2,:3840]).max(),40)     # the same cells, not shifted by 128
        self.assertLess(np.median(np.abs(square[0,:2,rows].T-light[0,:2,:3840])),2)

    def test_without_it_the_square_model_is_used(self):
        engine = Mock()
        vision_yolo.persons(np.zeros((360,640,3),np.uint8),engine)
        self.assertEqual(engine.run.call_args[0][1]["images"].shape,(1,3,640,640))


if __name__=="__main__":
    unittest.main()
