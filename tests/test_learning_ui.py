import unittest
from unittest.mock import patch
from pathlib import Path
try:
 import gymnasium
except ImportError:
 gymnasium=None

@unittest.skipIf(gymnasium is None,'Optional RL dependencies required')
class LearningTests(unittest.TestCase):
 def test_checkpoint_id_is_allowlisted(self):
  from maritime.rl.catalog import load_policy
  with self.assertRaises(ValueError):load_policy('../../arbitrary.zip')
 def test_ppo_rejects_untrained_settings(self):
  from maritime.server import simulate
  for params in ({'margin':10},{'cruise_speed':2},{'model':{'yaw_time':3}}):
   with self.assertRaisesRegex(ValueError,'trained motion defaults'):
    simulate(dict(scenario='clear',planner='ppo',**params))
 def test_original_matches_evaluation_adapter(self):
  from maritime.rl.catalog import checkpoints,load_policy
  if 'original' not in checkpoints():self.skipTest('Train a checkpoint first')
  from maritime.server import simulate
  from maritime.rl.evaluate import PPOPlanner
  from maritime.benchmark import run
  a=simulate(dict(scenario='head_on',planner='ppo',checkpoint='original'))
  b=run('head_on','ppo',policy=PPOPlanner(load_policy('original')))
  self.assertEqual([f['own'] for f in a['trace']],[f['own'] for f in b['trace']])
 def test_episode_lookup(self):
  from maritime.rl.catalog import sample
  with patch('maritime.rl.catalog.history',return_value={'episodes':[]}):
   with self.assertRaises(ValueError):sample(999)

 def test_versions_and_frozen_cases(self):
  from maritime.rl.catalog import history,sample,public_checkpoints,directory
  from maritime.server import templates,simulate
  with self.assertRaises(ValueError):directory('../escape')
  for version in ('v1','v2'):
   rows=[r for r in history(version)['episodes'] if r['sample']]
   for row in rows:
    result=sample(row['episode'],version)
    self.assertEqual(result['training_version'],version)
    self.assertEqual(result['trace'][-1]['training_steps'],row['steps'])
  cases=templates()
  if 'eval-v2-1000000' not in cases:self.skipTest('No frozen evaluation cases')
  from maritime.benchmark import run
  from maritime.rl.evaluate import PPOPlanner
  from maritime.rl.catalog import load_policy
  for checkpoint in ('original','v2-200704'):
   a=simulate(dict(scenario='eval-v2-1000000',planner='ppo',checkpoint=checkpoint))
   b=run('multi_crossing',mode='ppo',config=cases['eval-v2-1000000'],policy=PPOPlanner(load_policy(checkpoint)))
   self.assertEqual(a['trace'],__import__('maritime.benchmark',fromlist=['add_projections']).add_projections(b)['trace'])

 def test_curriculum_transitions_match_logged_boundaries(self):
  from maritime.rl.catalog import history
  v4=history('v4')
  if v4['episodes']:
   self.assertEqual([r['step'] for r in v4['curriculum_transitions']],[32768,98304,196608,327680])
   self.assertTrue(all(r['reason']=='residence_deadline' for r in v4['curriculum_transitions']))
  v3=history('v3')
  if v3['checkpoints']:
   self.assertEqual([r['step'] for r in v3['curriculum_transitions']],[32768,81920,131072,196608])
  self.assertEqual(history('v1')['curriculum_transitions'],[])
