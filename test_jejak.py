import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jejak
from interceptions import Interceptions
from test_interceptions import passing


class TrailTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/("analisis_1"+jejak.ENDING)

    def fill(self,trail,rows,shots=()):
        for now,touch,ball,men in rows:
            trail.add(now,touch,-1,"",ball,men,[m[1:] for m in men],1,False,shots)

    def test_the_replay_finds_what_was_found_live(self):
        rows,live,trail = passing(took=6),Interceptions(),jejak.Trail()
        for now,touch,ball,men in rows:
            live.observe(now,touch,ball,men,[m[1:] for m in men])
        live.settle(30.,())
        self.fill(trail,rows[:4])
        trail.save(self.path,100.,1,("Merah","Putih"))
        self.fill(trail,rows[4:])
        trail.save(self.path,105.,1,("Merah","Putih"))          # too soon
        self.assertEqual(len(trail.rows),len(rows)-4)
        trail.save(self.path,106.,1,("Merah","Putih"),True)     # the program is closed
        one = jejak.replay(self.path)[1]
        self.assertEqual((one["cuts"].done,one["cuts"].lost),(live.done,live.lost))
        self.assertEqual(len(live.done),1)
        self.assertEqual(one["tim"],["Merah","Putih"])

    def test_shots_and_matches_are_kept_apart(self):
        trail = jejak.Trail()
        self.fill(trail,passing()[:2],[(1.,"a",12.)])
        self.fill(trail,passing()[2:3],[(1.,"a",12.),(2.,"b",9.)])
        trail.save(self.path,1.,1,None,True)
        self.fill(trail,passing()[:1])
        trail.save(self.path,2.,2,None,True)
        found = jejak.replay(self.path)
        self.assertEqual([one["shots"] for one in found.values()],[[(1.,"a"),(2.,"b")],[]])

    def test_only_the_newest_files_stay(self):
        others = [self.path.with_name(f"analisis_0{i}{jejak.ENDING}") for i in range(3)]
        mine = self.path.with_name("analisis_0.csv")
        for other in (*others,mine):
            other.write_bytes(b"")
        trail = jejak.Trail()
        self.fill(trail,passing()[:1])
        with patch.object(jejak,"KEEP",2):
            trail.save(self.path,1.,1,None)
        self.assertEqual([p.exists() for p in (*others,mine,self.path)],[False,False,True,True,True])


if __name__=="__main__":
    unittest.main()
