import unittest
from collections import Counter
from maritime.v7.env import V7Env,rehearsal_level
from maritime.v7.metrics import approaches

class V7Tests(unittest.TestCase):
    def test_rehearsal(self):
        c=Counter(rehearsal_level(i,4) for i in range(10000))
        self.assertTrue(1800<c[0]<2200);self.assertTrue(5800<c[4]<6200)
        self.assertEqual(rehearsal_level(1,0),0)
    def test_reset_reproducibility_and_stage(self):
        a=V7Env(curriculum=True);b=V7Env(curriculum=True)
        a.curriculum_stage=b.curriculum_stage=3
        a.reset(seed=42);b.reset(seed=42)
        self.assertEqual(a.config,b.config);self.assertEqual(a.case_seed,b.case_seed)
        self.assertEqual(a.config['generator_metadata']['difficulty'],rehearsal_level(a.case_seed,3))
        before=a.case_seed;a.reset();self.assertNotEqual(a.case_seed,before)
    def test_close_approach_entries_and_duration(self):
        trace=[dict(clearances_m={'T1':a,'P1':b}) for a,b in [(31,40),(25,40),(19,18),(19,18),(31,40),(29,40),(20,40),(0,40)]]
        m=approaches(trace)
        self.assertEqual(m['near_miss_entries'],3);self.assertEqual(m['margin_entries'],3)
        self.assertEqual(m['seconds_inside_margin'],3);self.assertEqual(m['seconds_inside_near_miss'],6)
    def test_fixed_scenario_matches_training_transition(self):
        import numpy as np
        from maritime.v6.env import V6Env
        from maritime.benchmark import scenario_config
        a=V6Env(config=scenario_config('head_on'));b=V7Env(config=scenario_config('head_on'))
        np.testing.assert_array_equal(a.reset()[0],b.reset()[0])
        for action in [52,46,59,104]:
            x=a.step(action);y=b.step(action)
            np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1:4],y[1:4])
            self.assertEqual(x[4]['transition_trace'],y[4]['transition_trace'])
    def test_api_supports_seed_variants_and_close_approaches(self):
        import numpy as np
        from unittest.mock import patch
        from maritime.server import simulate
        class Fixed:
            def predict(self,obs,deterministic=True):return np.asarray(52),None
        with patch('maritime.rl.catalog.load_policy',return_value=Fixed()):
            r=simulate(dict(scenario='head_on',planner='ppo',checkpoint='v7s44-test',protocol='v5',shield=False))
        self.assertEqual(r['policy_version'],'v7');self.assertTrue(r['collision'])
        self.assertGreater(r['approaches']['seconds_inside_margin'],0)
    def test_noncollision_close_approach_is_counted(self):
        from maritime.v7.metrics import summarize
        common=dict(reached=False,collision=False,timeout=True,margin_violation=True,minimum_clearance_m=10,
                    elapsed_s=10,rule_checks={},safety_filter=dict(proposed_violations={},executed_violations={},interventions=0,infeasible_decisions=0),
                    approaches=dict(margin_entries=1,near_miss_entries=1,seconds_inside_margin=3,seconds_inside_near_miss=5,observed_seconds=10))
        r=summarize([common,dict(common,collision=True,timeout=False,minimum_clearance_m=-1)])
        self.assertEqual(r['collision_free_margin_breaches'],1);self.assertEqual(r['near_miss_runs'],2)
        self.assertEqual(r['fraction_time_inside_margin'],.3)
