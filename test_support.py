import json
import unittest

from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from support import Support, support_text


class SupportTests(unittest.TestCase):
    def attack(self,support,start,team=0,up=5,way=1,seconds=3,x=85.,near=True,**new):
        turn = lambda u:u if (way==1)==(team==0) else 105-u
        men = [(team,turn(x if near and n==0 else 75.),34.+n) for n in range(up)]+[(team,turn(40.),20.)]+[(1-team,turn(90.),50.)]*4
        for n in range(round(seconds*5)):
            support.observe(start+n/5,(turn(x),34.),men,way,**new)
        support.observe(start+seconds,(turn(50.),34.),men,way)

    def test_counted_for_both_sides_and_directions(self):
        for way in (1,-1):
            s = Support()
            self.attack(s,0,0,5,way)
            self.attack(s,10,0,8,way)
            self.attack(s,20,1,3,way)
            self.assertEqual([(i,n) for _,i,n in s.done],[(0,5),(0,8),(1,3)])
            found = s.stats(30)
            self.assertEqual((found["ikut_naik_a_laga"],found["naik_ramai_a_laga"],found["ikut_naik_b_laga"]),(6.5,1,3))
            self.assertEqual(s.stats(75)["ikut_naik_a_60s"],"")

    def test_what_is_no_attack(self):
        s = Support()
        self.attack(s,0,seconds=.6)                 # a glimpse
        self.attack(s,10,x=66.)                     # still in midfield
        self.attack(s,20,near=False)                # nobody of his own at the ball
        self.attack(s,30,way=None)
        for n in range(40):                         # the other side plays the ball at its own back, in reach of an attacker
            s.observe(50+n/5,(85.,34.),[(1,86.,34.),(0,90.,40.),(0,80.,30.)],1)
        s.close()
        self.attack(s,40,stop=True)
        self.assertEqual(s.done,[])

    def test_text(self):
        s = Support()
        for k in range(3):
            self.attack(s,10*k,0,6)
            self.attack(s,10*k+5,1,2)
        self.assertEqual(support_text(s.stats(60),("CZE","ARG")),
                         "IKUT MENYERANG:  CZE rata-rata 6 orang (banyak yang naik, 3 serangan)   |   ARG rata-rata 2 orang (sedikit yang naik, 3 serangan)")
        self.assertEqual(support_text(Support().stats(60),("CZE","ARG")),"")

    def test_kept_after_a_restart(self):
        old,new = MatchPatterns(),MatchPatterns()
        old.support.done = [(5.,0,6)]
        data = json.loads(json.dumps(snapshot(old)))
        restore(new,data,100.,swapped=True)
        self.assertEqual(new.support.done,[(105.,1,6)])
        del data["support"]
        restore(MatchPatterns(),data,100.)          # from an older version


if __name__ == "__main__":
    unittest.main()
