import unittest
from maritime.benchmark import run
from maritime.core import Vessel
from maritime.planner import Planner
from maritime.server import simulate

class MultiTests(unittest.TestCase):
    def test_secondary_contact_rejects_candidates(self):
        a=Vessel(0,0,0)
        _,_,_,infeasible=Planner().plan(a,Vessel(1000,1000,0),Vessel(0,500,0),others=[Vessel(1,0,0)])
        self.assertTrue(infeasible)

    def test_tracks_and_commands_recorded(self):
        r=run('multi_crossing',limit=3)
        self.assertEqual(len(r['initial_targets']),3)
        self.assertEqual(len(r['trace'][0]['targets']),3)
        self.assertNotEqual(r['trace'][0]['targets'][1]['x'],r['initial_targets'][1]['x'])
        self.assertIn('acceleration_command',r['trace'][0])
        self.assertIn('steering_command',r['trace'][0])

    def test_no_multivessel_compliance_claim(self):
        r=simulate({'scenario':'multi_head_on','planner':'waypoint'})
        self.assertEqual(r['rule_checks'],{})
        self.assertIn('Not evaluated',r['monitor_scope'])
