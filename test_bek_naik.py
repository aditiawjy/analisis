import json
import unittest

from match_memory import restore, snapshot
from match_patterns import MatchPatterns
from player_form import PlayerForm, backs_list, backs_text

NAMES = {"a":"MON","b":"LIV"}
BACK,STRIKER,MAKER,KEEPER = (3,"FABINHO"),(11,"SALAH"),(10,"SILVA"),(1,"ALISSON")


class BackTests(unittest.TestCase):
    """Team a plays from left to right, team b defends the goal at 105 metres."""
    def setUp(self):
        self.f = PlayerForm()
        self.now = 0.

    def play(self,right,ball,touch,seconds=1.,rest=9.):
        for _ in range(round(seconds*10)):
            self.f.observe(self.now,(MAKER,right),1,(ball,34.),touch,())
            self.now = round(self.now+.1,3)
        self.now += rest

    def defend(self,who=BACK,times=3):
        for _ in range(times):
            self.play(who,85.,0)

    def attack(self,who=BACK,times=2,**new):
        for _ in range(times):
            self.play(who,25.,1,**new)

    def text(self,form=None):
        return backs_text((form or self.f).backs(),NAMES)

    def test_a_defender_who_joins_the_attack(self):
        self.defend()
        self.assertEqual(self.text(),"")
        self.attack()
        self.assertEqual(self.text(),"BEK IKUT NAIK:  LIV FABINHO 2x")
        self.assertEqual(backs_list(self.f.backs(),"b"),"FABINHO (3) 2")
        self.assertEqual(backs_list(self.f.backs(),"b",False),"")

    def test_one_who_was_not_seen_up_front(self):
        self.defend()
        self.assertEqual(backs_list(self.f.backs(),"b",False),"FABINHO (3)")
        self.play(BACK,50.,1)                       # only to the halfway line
        self.attack(times=2,seconds=.2)             # a glimpse, or one shirt read wrongly
        self.assertEqual(backs_list(self.f.backs(),"b",False),"FABINHO (3)")

    def test_strikers_and_the_keeper_are_no_defenders(self):
        self.defend(STRIKER,3)
        self.attack(STRIKER,8)
        self.defend(KEEPER,4)
        self.attack(KEEPER,2)
        self.assertEqual([r["name"] for r in self.f.backs() if r["team"]=="b"],[])

    def test_one_long_attack_counts_once(self):
        self.defend()
        self.attack(times=4,rest=2.)
        self.assertEqual(self.f.backs()[0]["up"],1)

    def test_a_corner_is_no_joining_in(self):
        self.defend()
        for _ in range(3):
            self.f.corner(self.now,"b")
            self.play(BACK,10.,1,rest=20.)
        self.assertEqual([r["up"] for r in self.f.backs() if r["team"]=="b"],[0])
        self.play(BACK,10.,1)                       # long after the corner
        self.assertEqual([r["up"] for r in self.f.backs() if r["team"]=="b"],[1])

    def test_two_readings_of_one_man_are_added(self):
        self.defend()
        i = self.f.shown[1]
        self.attack((3,"XQZWVK"))
        j = next(k for k,p in enumerate(self.f.players) if p["name"][1]=="XQZWVK")
        self.f.join(i,j)
        self.assertEqual([(r["up"],r["back"]) for r in self.f.backs()],[(2,3)])

    def test_kept_after_a_restart_and_older_files_still_open(self):
        p = MatchPatterns()
        self.defend()
        self.attack()
        p.form = self.f
        data = json.loads(json.dumps(snapshot(p)))
        new = MatchPatterns()
        restore(new,data,1000.)
        self.assertEqual(self.text(new.form),"BEK IKUT NAIK:  LIV FABINHO 2x")
        for player in data["form"]["players"]:
            del player["naik"],player["jaga"],player["episode"]
        old = MatchPatterns()
        restore(old,data,1000.)
        self.assertEqual(old.form.backs(),[])


if __name__=="__main__":
    unittest.main()
