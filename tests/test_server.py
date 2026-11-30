import unittest
from dataclasses import asdict
from maritime.server import simulate, templates
from maritime.core import Model, Vessel, step
from maritime.planner import Planner


class ServerTests(unittest.TestCase):
    def test_canonical_result(self):
        r=simulate({'scenario':'head_on'})
        self.assertTrue(r['reached'])
        self.assertIn('substantial_starboard_turn',r['rule_checks'])
        self.assertEqual(r['monitor_scope'],'Canonical scenario checks')

    def test_edited_model_applies_to_simulation_and_projection(self):
        r=simulate({'scenario':'clear','planner':'waypoint','model':{'max_speed':1},
                    'cruise_speed':1,'vessels':{'own':{'speed':0},'goal':{'y':40}}})
        self.assertTrue(r['reached'])
        self.assertTrue(all(f['own']['speed']<=1 for f in r['trace']))
        self.assertEqual(r['rule_checks'],{})
        f=r['trace'][0]
        v=Vessel(**f['own'])
        for _ in range(4): v=step(v,f['course'],f['speed'],1,Model(max_speed=1))
        self.assertEqual(f['projection'][1],[v.x,v.y])

    def test_planner_model_and_cruise(self):
        model=Model(max_speed=1,acceleration=.05)
        p=Planner(model=model,cruise_speed=.8)
        self.assertEqual(p.model,model)
        _,speed,_,_=p.plan(Vessel(0,0,0,0),Vessel(500,500,0),Vessel(0,600,0))
        self.assertLessEqual(speed,.8)

    def test_bad_requests(self):
        for body in [[],{}, {'scenario':'missing'}, {'scenario':'clear','planner':'unknown'},
                     {'scenario':'clear','margin':float('nan')},
                     {'scenario':'clear','model':{'mass':10}},
                     {'scenario':'clear','model':{'max_speed':-1}},
                     {'scenario':'clear','vessels':{'own':{'speed':99}}},
                     {'scenario':'clear','vessels':{'target':{'x':float('inf')}}},
                     {'scenario':'clear','model':{'max_speed':1}}]:
            with self.subTest(body=body),self.assertRaises(ValueError): simulate(body)

    def test_templates_independent(self):
        a=templates();a['head_on']['own']['x']=900
        self.assertEqual(templates()['head_on']['own']['x'],0)
