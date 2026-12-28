import sys
import unittest
from unittest.mock import patch

import monitor_video


class LogOptionTests(unittest.TestCase):
    def chosen(self,*options):
        with patch.object(sys,"argv",["monitor_video.py","--sumber","laga.mp4",*options]), \
                patch.object(monitor_video,"run_stream_monitor") as run:
            monitor_video.main()
        return run.call_args.args[4]

    def test_log_is_kept_unless_refused(self):
        self.assertEqual(self.chosen(),"auto")
        self.assertEqual(self.chosen("--log","auto"),"auto")
        self.assertEqual(self.chosen("--log","lain.csv"),"lain.csv")
        self.assertIsNone(self.chosen("--tanpa-log"))


if __name__ == "__main__":
    unittest.main()
