import unittest
from math import radians
import numpy as np
from gymnasium.utils.env_checker import check_env
from maritime.core import Vessel
from maritime.benchmark import scenario_config
from maritime.v5.env import V5Env
from maritime.v5.encounters import Encounters,Encounter
from maritime.v6.env import V6Env
from maritime.v6.control import command,HOLD_START,GOAL_ACTION,ACTION_COUNT,OFFSETS

class V6Tests(unittest.TestCase):
    def test_holding_duty_is_representable_after_drift(self):
        own=Vessel(0,0,radians(5.7288),2.61)
        encounters=Encounters();encounters.states[3]=Encounter('stand_on',0,2.37,0)
        self.assertEqual(command(HOLD_START+3,own,encounters,Vessel(0,600,0)),(0,2.37))
        self.assertEqual(command(HOLD_START,own,encounters,Vessel(0,600,0)),(own.heading,own.speed))
    def test_invalid_actions_and_gym_contract(self):
        env=V6Env();check_env(env,skip_render_check=True)
        env.reset(seed=42)
        for action in [-1,ACTION_COUNT,.5,[1],float('nan')]:
            with self.assertRaises(ValueError):env.step(action)
    def test_raw_training_preserves_proposal_and_penalizes_risk(self):
        env=V6Env(config=scenario_config('head_on'));env.reset()
        _,_,_,_,info=env.step(OFFSETS.index(-45)*6+4)
        d=info['decision']
        self.assertFalse(d['enabled']);self.assertFalse(d['intervened'])
        self.assertEqual(d['proposed'],d['executed'])
        self.assertLess(info['reward_terms']['rules'],0)
        self.assertEqual(info['reward_terms']['intervention'],0)
    def test_v5_rewards_and_dynamics_are_unchanged_for_identical_commands(self):
        for shield in [False,True]:
            a=V5Env(config=scenario_config('head_on'),shield=shield)
            b=V6Env(config=scenario_config('head_on'),shield=shield)
            np.testing.assert_array_equal(a.reset()[0],b.reset()[0])
            for _ in range(10):
                x=a.step([6,4]);y=b.step(OFFSETS.index(0)*6+4)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[1:4],y[1:4])
                self.assertEqual(x[4]['reward_terms'],y[4]['reward_terms'])
                self.assertEqual(x[4]['transition_trace'],y[4]['transition_trace'])
    def test_api_uses_v6_environment_and_requires_shared_protocol(self):
        from unittest.mock import patch
        from maritime.server import simulate
        from maritime.v6.evaluate import rollout
        class Fixed:
            def predict(self,obs,deterministic=True):return np.asarray(OFFSETS.index(0)*6+4),None
        body=dict(scenario='head_on',planner='ppo',checkpoint='v6-test',protocol='v5',shield=False)
        expected=rollout(Fixed(),scenario_config('head_on'),False,'head_on')
        with patch('maritime.rl.catalog.load_policy',return_value=Fixed()):
            result=simulate(body)
            self.assertEqual(result['policy_version'],'v6')
            self.assertEqual(result['collision'],expected['collision'])
            self.assertEqual([f['own'] for f in result['trace']],[f['own'] for f in expected['trace']])
            with self.assertRaisesRegex(ValueError,'scenario-specific'):
                simulate(dict(body,protocol='legacy'))
    def test_exact_hold_satisfies_stand_on_predicate(self):
        from maritime.v5.control import assess
        own=Vessel(0,0,radians(5.7288),2.37)
        contacts=[Vessel(-250,250,radians(90),2.37)]
        encounters=Encounters();encounters.states[0]=Encounter('stand_on',0,2.37,0)
        course,speed=command(HOLD_START,own,encounters,Vessel(0,600,0))
        report=assess(encounters,own,contacts,[],course,speed)
        self.assertNotIn('rule17_hold',report['violations'])
