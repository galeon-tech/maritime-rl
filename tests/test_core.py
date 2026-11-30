import unittest
from math import pi, radians
from maritime.core import *
from maritime.planner import Planner, classify
from maritime.benchmark import run, evaluate


class CoreTests(unittest.TestCase):
    def test_actuator_bounds(self):
        v=Vessel(0,0,0,0)
        for _ in range(30):
            n=step(v,pi/2,99,1)
            self.assertLessEqual(abs(n.steering-v.steering),.120001)
            self.assertLessEqual(n.speed-v.speed,.250001)
            self.assertLessEqual(n.speed,4)
            self.assertLessEqual(abs(wrap(n.heading-v.heading)),.13)
            v=n

    def test_no_pivot(self):
        v=Vessel(0,0,0,0)
        for _ in range(20): v=step(v,pi/2,0,1)
        self.assertEqual(v.heading,0)

    def test_swept_collision(self):
        self.assertLess(swept_clearance(Vessel(-20,0,0),Vessel(20,0,0),Vessel(0,0,0),Vessel(0,0,0)),0)

    def test_polygon(self):
        poly=[(-1,-1),(1,-1),(1,1),(-1,1)]
        self.assertLess(polygon_clearance(Vessel(-10,0,0),Vessel(10,0,0),poly),0)
        self.assertGreater(polygon_clearance(Vessel(-10,20,0),Vessel(10,20,0),poly),0)
        self.assertLess(polygon_clearance(Vessel(0,0,0),Vessel(0,0,0),poly),0)

    def test_cpa(self):
        t,d=cpa(Vessel(0,0,0),Vessel(0,300,pi))
        self.assertAlmostEqual(t,50)
        self.assertAlmostEqual(d,0)

    def test_roles(self):
        a=Vessel(0,0,0)
        for b,role in [(Vessel(0,300,pi),'head_on'),(Vessel(150,150,-pi/2),'give_way'),
                       (Vessel(-150,150,pi/2),'stand_on'),(Vessel(0,100,0,1),'overtaking'),
                       (Vessel(0,-100,0,4),'overtaken')]:
            self.assertEqual(classify(a,b),role)

    def test_infeasible_explicit(self):
        _,_,_,failed=Planner().plan(Vessel(0,0,0),Vessel(1,0,0),Vessel(0,500,0))
        self.assertTrue(failed)

    def test_negative_baseline(self):
        self.assertTrue(run('head_on','waypoint')['collision'])

    def test_encounters(self):
        for scenario in ['head_on','crossing_give_way','crossing_stand_on','overtaking','being_overtaken','static_obstacle','exclusion','clear']:
            with self.subTest(scenario=scenario):
                result=run(scenario)
                self.assertFalse(result['collision'])
                self.assertTrue(result['reached'])
                self.assertTrue(all(result['rule_checks'].values()),result['rule_checks'])

    def test_monitor_rejects_port(self):
        trace=[dict(time=1,own=asdict(Vessel(0,0,-.5)),target=asdict(Vessel(0,300,pi)))]
        self.assertFalse(evaluate(trace,Vessel(0,0,0),'head_on')['no_initial_port_turn'])


from dataclasses import asdict
if __name__=='__main__': unittest.main()
