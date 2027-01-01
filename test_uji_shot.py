import unittest

from uji_shot import evaluate, pair


class ShotEvaluationTest(unittest.TestCase):
    def test_one_to_one_and_minimum_difference(self):
        expected = [{"t": 10}, {"t": 14}]
        predicted = [{"t": 12}, {"t": 15}]
        a, b, pairs = pair(expected, predicted, 3)
        self.assertEqual([(a[i]["t"], b[j]["t"]) for i, j in pairs], [(10, 12), (14, 15)])

    def test_missing_extra_and_unreviewed_interval(self):
        labels = [{"laga": "1", "waktu": "12:00:10", "tim": "AAA", "sot": "ya"},
                  {"laga": "1", "waktu": "12:00:30", "tim": "BBB", "sot": "tidak"}]
        predictions = [{"laga": "1", "waktu": "12:00:11", "tim": "AAA", "hasil": "ditangkap"},
                       {"laga": "1", "waktu": "12:00:32", "tim": "AAA", "hasil": "mental"},
                       {"laga": "1", "waktu": "12:01:00", "tim": "AAA", "hasil": "gol"}]
        windows = [{"laga": "1", "mulai": "12:00:00", "selesai": "12:00:40"}]
        matched, missed, extra = evaluate(labels, predictions, windows, 5)
        self.assertEqual((len(matched), len(missed), len(extra)), (1, 1, 1))
        self.assertEqual(missed[0]["tim"], "BBB")

    def test_reject_unreviewed_label(self):
        with self.assertRaises(ValueError):
            evaluate([{"laga": "1", "waktu": "12:01:00", "tim": "AAA", "sot": "ya"}], [],
                     [{"laga": "1", "mulai": "12:00:00", "selesai": "12:00:40"}], 5)


if __name__ == "__main__":
    unittest.main()
