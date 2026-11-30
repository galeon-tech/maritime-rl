import unittest
from math import pi
from dataclasses import replace
from maritime.core import Vessel
from maritime.planner import Planner, classify
from maritime.benchmark import run


class PolicyTests(unittest.TestCase):
    def test_classification_rotation(self):
        self.assertEqual(classify(Vessel(0,0,pi/2),Vessel(150,-150,pi)), 'give_way')

    def test_responsibility_persists(self):
        p=Planner()
        a,b=Vessel(0,0,0),Vessel(0,300,pi)
        p.plan(a,b,Vessel(0,600,0))
        p.plan(replace(a,heading=.5),b,Vessel(0,600,0))
        self.assertEqual(p.role,'head_on')

    def test_stand_on_then_non_yielding_escalation(self):
        p=Planner()
        course,speed,role,_=p.plan(Vessel(0,0,0),Vessel(-150,150,pi/2),Vessel(0,600,0))
        self.assertEqual((course,speed,role),(0,3,'stand_on'))
        course,_,_,_=p.plan(Vessel(0,60,0),Vessel(-90,150,pi/2),Vessel(0,600,0))
        self.assertGreater(course,0)

    def test_deterministic_physics(self):
        a,b=run('clear',limit=10),run('clear',limit=10)
        self.assertEqual(a['trace'],b['trace'])

    def test_infeasibility_not_success(self):
        config=dict(own=dict(x=0,y=0,heading=0),target=dict(x=1,y=0,heading=0),goal=dict(x=0,y=600,heading=0))
        result=run('clear',config=config)
        self.assertTrue(result['collision'])
        self.assertFalse(result['reached'])
        self.assertGreater(result['infeasible_replans'],0)
