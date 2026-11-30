import unittest
from math import pi
from maritime.core import Vessel

class V3Tests(unittest.TestCase):
 def test_idle_cost_and_progress(self):
  from maritime.rl.env import NavigationEnv
  from maritime.benchmark import scenario_config
  for distance in (200,400,600):
   cfg=scenario_config('clear');cfg['own']['speed']=0;cfg['goal']['y']=distance
   env=NavigationEnv(config=cfg,reward_version='v3');env.reset()
   _,reward,_,_,info=env.step([0,-1])
   self.assertEqual(info['reward_terms']['progress'],0)
   self.assertLess(reward,0)
   env.reset();_,reward,_,_,info=env.step([0,1])
   self.assertGreater(info['reward_terms']['progress'],0)
 def test_collision_has_no_distance_refund(self):
  from maritime.rl.env import NavigationEnv
  from maritime.benchmark import scenario_config
  cfg=scenario_config('clear');cfg['target']=cfg['own'].copy()
  env=NavigationEnv(config=cfg,reward_version='v3');env.reset()
  _,reward,terminal,_,info=env.step([0,1])
  self.assertTrue(terminal);self.assertEqual(info['reward_terms']['collision'],-100)
  self.assertLessEqual(info['reward_terms']['progress'],.7)
  self.assertLess(reward,-99)
 def test_head_on_direction_and_emergency(self):
  from maritime.rl.rules import RuleProxies
  own=Vessel(0,0,0,3);target=Vessel(0,400,pi,3)
  self.assertLess(RuleProxies().penalties(own,[target],-.4,3)['rule14_port'],0)
  self.assertEqual(RuleProxies().penalties(own,[target],.4,3)['rule14_port'],0)
  self.assertEqual(RuleProxies().penalties(own,[Vessel(0,30,pi,3)],-.4,3)['rule14_port'],0)
 def test_crossing_is_not_blanket_port_prohibition(self):
  from maritime.rl.rules import RuleProxies
  terms=RuleProxies().penalties(Vessel(0,0,0),[Vessel(200,200,-pi/2)],-.4,1)
  self.assertEqual(terms['rule14_port'],0)
 def test_stand_on_suspension(self):
  from maritime.rl.rules import RuleProxies
  own=Vessel(0,0,0);target=Vessel(-200,200,pi/2)
  self.assertLess(RuleProxies().penalties(own,[target],.4,3)['rule17_hold'],0)
  self.assertEqual(RuleProxies().penalties(own,[Vessel(-60,60,pi/2)],.4,3)['rule17_hold'],0)
 def test_curriculum_and_gym(self):
  from maritime.rl.curriculum import stage_at,case
  from maritime.rl.env import NavigationEnv
  from gymnasium.utils.env_checker import check_env
  self.assertEqual([stage_at(n) for n in [0,32768,81920,131072,196608]],[0,1,2,3,4])
  for stage in range(5):self.assertEqual(case(10,stage),case(10,stage))
  check_env(NavigationEnv(reward_version='v3',curriculum=True),skip_render_check=True)
