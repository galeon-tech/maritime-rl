import unittest,copy
from math import pi,radians
import numpy as np
from maritime.core import Vessel,Model,wrap
from maritime.benchmark import scenario_config
from maritime.v5.mission import mission_budget
from maritime.v5.encounters import Encounters
from maritime.v5.control import command,assess,filter_action
from maritime.v5.env import V5Env,V5_OBS_SIZE

class V5Tests(unittest.TestCase):
 def test_budget_scales_and_is_policy_independent(self):
  short=scenario_config('clear');short['goal']['y']=150
  long=scenario_config('clear')
  self.assertLess(mission_budget(short)['seconds'],mission_budget(long)['seconds'])
  obstacle=scenario_config('exclusion')
  self.assertGreater(mission_budget(obstacle)['route_length_m'],600)
  self.assertEqual(mission_budget(long),mission_budget(copy.deepcopy(long)))
 def test_categorical_actions_are_distinct_and_never_silently_clipped(self):
  own=Vessel(0,0,.2,1.3)
  self.assertEqual(command([6,5],own),(wrap(own.heading),own.speed))
  self.assertNotEqual(command([1,4],own),command([2,4],own))
  for a in ([100,1],[-1,1],[1.5,1],[float('nan'),1]):
   with self.assertRaises(ValueError):command(a,own)
 def test_head_on_duty_persists_when_cpa_improves(self):
  own=Vessel(0,0,0);contacts=[Vessel(0,300,pi)]
  state=Encounters();state.update(own,contacts,0)
  turned=Vessel(0,0,.6)
  state.update(turned,contacts,2)
  self.assertEqual(state.states[0].role,'head_on')
  report=assess(state,turned,contacts,[],-.5,3)
  self.assertIn('rule14_port',report['violations'])
 def test_stand_on_holds_at_50_seconds_then_latches_escalation(self):
  own=Vessel(0,0,0);contacts=[Vessel(-150,150,pi/2)]
  state=Encounters();state.update(own,contacts,0)
  self.assertFalse(state.states[0].escalated)
  report=assess(state,own,contacts,[],.5,3)
  self.assertIn('rule17_hold',report['violations'])
  state.update(own,[Vessel(-30,30,pi/2)],30)
  self.assertTrue(state.states[0].escalated)
  self.assertNotIn('rule17_hold',assess(state,own,[Vessel(-30,30,pi/2)],[],.5,3)['violations'])
 def test_slowing_to_pass_astern_does_not_require_starboard_turn(self):
  own=Vessel(0,0,0);contacts=[Vessel(150,150,-pi/2)]
  state=Encounters();state.update(own,contacts,0)
  report=assess(state,own,contacts,[],0,.75)
  self.assertEqual(report['violations'],[])
 def test_shield_intervenes_and_infeasible_is_explicit(self):
  own=Vessel(0,0,0);contacts=[Vessel(0,300,pi)];goal=Vessel(0,600,0,0)
  state=Encounters();state.update(own,contacts,0)
  decision=filter_action(state,own,contacts,goal,[],-pi/2,3)
  self.assertTrue(decision['intervened']);self.assertFalse(decision['infeasible'])
  self.assertEqual(decision['executed']['violations'],[])
  bad=filter_action(Encounters(),own,[own],goal,[],0,3)
  self.assertTrue(bad['infeasible'])
 def test_deadline_terminal_external_cutoff_truncated(self):
  cfg=scenario_config('clear');cfg['own']['speed']=0;cfg['goal']['y']=150
  env=V5Env(config=cfg,shield=False);env.reset()
  while not env.finished:_,_,terminated,truncated,info=env.step([6,0])
  self.assertTrue(terminated);self.assertFalse(truncated)
  self.assertEqual(info['termination_reason'],'mission_deadline')
  self.assertEqual(info['reward_terms']['deadline'],-50)
  env=V5Env(config=cfg,shield=False,max_steps=1);env.reset()
  _,_,terminated,truncated,info=env.step([6,0])
  self.assertFalse(terminated);self.assertTrue(truncated)
  self.assertEqual(info['reward_terms']['deadline'],0)
 def test_observable_history_and_shared_rule_reward(self):
  env=V5Env(config=scenario_config('head_on'));obs,_=env.reset()
  self.assertEqual(obs.shape,(V5_OBS_SIZE,));self.assertGreater(sum(obs[108:196]),0)
  _,_,_,_,info=env.step([1,4])
  flags=info['decision']['proposed']['violations']
  self.assertEqual(info['reward_terms']['rules'],-5.2*len(flags))
  self.assertTrue(info['decision']['intervened'])
 def test_gym_contract(self):
  from gymnasium.utils.env_checker import check_env
  check_env(V5Env(config=scenario_config('clear')),skip_render_check=True)
 def test_hold_has_feasible_contingency_and_stop_remains_available(self):
  own=Vessel(0,0,0);contacts=[Vessel(-150,150,pi/2)]
  state=Encounters();state.update(own,contacts,0)
  report=assess(state,own,contacts,[],0,3)
  self.assertIsNotNone(report['contingency']);self.assertEqual(report['violations'],[])
  self.assertEqual(command([6,0],own)[1],0)
 def test_real_ppo_uses_categorical_distribution_without_training(self):
  from stable_baselines3 import PPO
  from stable_baselines3.common.distributions import MultiCategoricalDistribution
  env=V5Env(config=scenario_config('clear'))
  policy=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
  self.assertIsInstance(policy.policy.action_dist,MultiCategoricalDistribution)
  obs,_=env.reset();action,_=policy.predict(obs)
  self.assertTrue(env.action_space.contains(action))
 def test_api_opt_in_and_legacy_protocol_preserved(self):
  from maritime.server import simulate
  old=simulate(dict(scenario='clear',planner='waypoint'))
  self.assertEqual(old['evaluation_protocol'],'legacy')
  self.assertEqual(old['replay_input']['limit'],300)
  new=simulate(dict(scenario='clear',planner='waypoint',protocol='v5',shield=False))
  self.assertEqual(new['mission_budget']['seconds'],mission_budget(scenario_config('clear'))['seconds'])
  self.assertFalse(new['safety_filter']['enabled'])
  from maritime.recording import rerun
  replay=rerun(new)
  self.assertEqual([f['own'] for f in replay['trace']],[f['own'] for f in new['trace']])
 def test_escape_feasibility_escalates_before_arbitrary_time_cutoff(self):
  from maritime.v5.control import prepare
  own=Vessel(0,0,0,3);contacts=[Vessel(0,-40,0,4)]
  state=Encounters();state.update(own,contacts,0)
  self.assertFalse(state.states[0].escalated)
  prepare(state,own,contacts,[])
  self.assertTrue(state.states[0].escalated)
  self.assertEqual(state.features(own)[10],1.)

 def test_v5_api_replay_matches_training_transition_and_filter_toggle(self):
  import numpy as np
  from unittest.mock import patch
  from maritime.server import simulate
  from maritime.v5.evaluate import rollout,summarize
  class Fixed:
   def predict(self,observation,deterministic=True):return np.array([1,4]),None
  policy=Fixed();cfg=scenario_config('head_on')
  for shield in (False,True):
   expected=rollout(policy,cfg,shield,'head_on')
   with patch('maritime.rl.catalog.load_policy',return_value=policy):
    actual=simulate(dict(scenario='head_on',planner='ppo',checkpoint='v5-0',protocol='v5',shield=shield))
   self.assertEqual([f['own'] for f in expected['trace']],[f['own'] for f in actual['trace']])
   self.assertEqual(actual['safety_filter'],expected['safety_filter'])
   self.assertEqual(actual['trace'][0]['course'],actual['trace'][0]['decision']['v5']['executed']['course'])
   self.assertEqual(len(actual['trace']),actual['elapsed_s'])
   self.assertEqual(summarize([actual])['timeouts'],int(actual['timeout']))
   self.assertEqual(actual['safety_filter']['interventions']>0,shield)
   __import__('json').dumps(actual,allow_nan=False)
  with patch('maritime.rl.catalog.load_policy',return_value=policy):
   with self.assertRaisesRegex(ValueError,'V5 checkpoints require'):
    simulate(dict(scenario='clear',planner='ppo',checkpoint='v5-0',protocol='legacy'))

 def test_v5_history_records_executed_commands_and_real_step_counters(self):
  from tempfile import TemporaryDirectory
  from pathlib import Path
  import numpy as np,json
  from stable_baselines3 import PPO
  from stable_baselines3.common.monitor import Monitor
  from stable_baselines3.common.vec_env import DummyVecEnv
  from maritime.rl.history import History
  cfg=scenario_config('head_on');cfg['goal']['y']=4
  env=DummyVecEnv([lambda:Monitor(V5Env(config=cfg))]);env.reset()
  policy=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
  with TemporaryDirectory() as directory:
   callback=History(Path(directory));callback.init_callback(policy)
   callback.on_training_start({},{});callback.on_rollout_start()
   _,rewards,dones,infos=env.step(np.array([[1,4]]));policy.num_timesteps=1
   callback.update_locals(dict(infos=infos,dones=dones,rewards=rewards,clipped_actions=np.array([[1,4]])))
   callback.on_step();callback.on_training_end()
   history=json.loads((Path(directory)/'history.json').read_text())
   self.assertEqual(len(history['episodes']),1)
   sample=json.loads((Path(directory)/'samples'/history['episodes'][0]['sample']).read_text())
   self.assertTrue(infos[0]['decision']['intervened'])
   self.assertEqual(sample['trace'][0]['course'],infos[0]['decision']['executed']['course'])
   self.assertEqual(sample['trace'][0]['training_steps'],1)
   self.assertEqual(sample['evaluation_protocol'],'v5')
   from unittest.mock import patch
   from maritime.rl.catalog import sample as recorded_sample
   with patch('maritime.rl.catalog.directory',return_value=Path(directory)):
    replay=recorded_sample(0,'v5')
   self.assertTrue(replay['safety_filter']['enabled'])
   self.assertEqual(replay['safety_filter']['interventions'],1)
  env.close()
