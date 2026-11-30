import json
import tempfile
import unittest
from dataclasses import asdict
from math import pi
from pathlib import Path
from maritime.core import Vessel
from maritime.planner import Planner
from maritime.benchmark import run, stress_config
from maritime.recording import save_run, rerun
from maritime.server import simulate


class SafetySuiteTests(unittest.TestCase):
    def test_obstructed_stand_on_completes_without_relaxing_margin(self):
        result=run('stand_on_obstruction')
        self.assertTrue(result['reached'])
        self.assertFalse(result['collision'])
        self.assertFalse(result['margin_violation'])
        self.assertLess(result['elapsed_s'],300)

    def test_secondary_contact_sets_responsibility(self):
        planner=Planner()
        course,_,role,failed=planner.plan(Vessel(0,0,0),Vessel(1000,1000,0,0),Vessel(0,600,0),others=[Vessel(0,300,pi)])
        self.assertEqual(role,'head_on')
        self.assertGreater(course,0)
        self.assertFalse(failed)
        self.assertEqual(planner.diagnostics['focus_contact'],'T2')

    def test_stand_on_does_not_bypass_polygon(self):
        planner=Planner()
        course,speed,_,_=planner.plan(Vessel(0,0,0),Vessel(-150,150,pi/2),Vessel(0,600,0),
                                    [[(-12,65),(12,65),(12,95),(-12,95)]])
        self.assertNotEqual((course,speed),(0,3))
        self.assertNotEqual(planner.diagnostics['reason'],'stand_on_hold')

    def test_stand_on_does_not_bypass_secondary_overlap(self):
        planner=Planner()
        *_,failed=planner.plan(Vessel(0,0,0),Vessel(-150,150,pi/2),Vessel(0,600,0),others=[Vessel(1,0,0,0)])
        self.assertTrue(failed)

    def test_escalation_does_not_revert_to_stand_on(self):
        planner=Planner()
        planner.plan(Vessel(0,60,0),Vessel(-90,150,pi/2),Vessel(0,600,0))
        self.assertTrue(planner.diagnostics['contacts'][0]['escalation'])
        planner.plan(Vessel(0,66,.3),Vessel(-84,150,pi/2),Vessel(0,600,0))
        self.assertNotEqual(planner.diagnostics['reason'],'stand_on_hold')
        self.assertTrue(planner.diagnostics['contacts'][0]['escalation'])

    def test_contacts_keep_separate_roles(self):
        planner=Planner()
        planner.plan(Vessel(0,0,0),Vessel(-150,150,pi/2),Vessel(0,600,0),others=[Vessel(0,300,pi)])
        self.assertEqual([c['role'] for c in planner.diagnostics['contacts']],['stand_on','head_on'])

    def test_collision_event_has_contact_and_swept_distance(self):
        result=run('secondary_head_on','waypoint')
        hits=[e for e in result['events'] if e['kind']=='collision']
        self.assertEqual(hits[-1]['contact'],'T2')
        self.assertLessEqual(hits[-1]['clearance_m'],0)
        self.assertEqual(result['trace'][-1]['nearest_contact'],'T2')
        self.assertTrue(any(e['kind']=='near_miss' for e in result['events']))

    def test_event_entries_not_every_tick(self):
        cfg=dict(own=asdict(Vessel(0,0,0,0)),target=asdict(Vessel(0,30,0,0)),goal=asdict(Vessel(0,500,0)))
        result=run('clear','waypoint',limit=4,config=cfg,cruise_speed=0)
        self.assertEqual(result['near_miss_entries'],1)

    def test_unannounced_turn_and_manifest_replay(self):
        result=run('traffic_turn','waypoint',limit=25)
        self.assertEqual(result['trace'][19]['target']['speed'],0)
        self.assertEqual(result['trace'][20]['target']['speed'],3)
        self.assertIn('traffic_manoeuvre',[e['kind'] for e in result['events']])
        with tempfile.TemporaryDirectory() as folder:
            saved=save_run(result,folder)
            loaded=json.loads((Path(folder)/f"{saved['run_id']}.json").read_text())
            repeated=rerun(loaded)
            self.assertEqual(result['trace'],repeated['trace'])
            self.assertEqual(result['events'],repeated['events'])
            self.assertTrue(repeated['same_engine'])
            modified=dict(result,runtime_p95_ms=999)
            self.assertEqual(saved['run_id'],save_run(modified,folder)['run_id'])

    def test_seeded_cases_reproducible_and_distinct(self):
        self.assertEqual(stress_config(7),stress_config(7))
        self.assertNotEqual(stress_config(7),stress_config(8))
        self.assertGreaterEqual(len(stress_config(7)['extras']),1)

    def test_custom_scenario_has_no_canonical_rule_verdict(self):
        result=run('crossing_give_way','waypoint',limit=2,config=stress_config(3))
        self.assertEqual(result['rule_checks'],{})

    def test_api_preserves_scripted_traffic(self):
        result=simulate({'scenario':'traffic_turn','planner':'waypoint'})
        self.assertTrue(any(e['kind']=='traffic_manoeuvre' for e in result['events']))

    def test_api_secondary_contact_override_and_validation(self):
        r=simulate({'scenario':'secondary_head_on','planner':'waypoint','extras':[dict(x=1,y=0,heading=0,speed=0)]})
        self.assertTrue(r['collision'])
        self.assertEqual(r['rule_checks'],{})
        for extras in [None,[{}]*8,[{'x':float('nan')}],[{'mass':1}]]:
            with self.assertRaises(ValueError): simulate({'scenario':'clear','extras':extras})

if __name__=='__main__': unittest.main()
