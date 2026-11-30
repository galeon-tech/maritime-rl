import unittest
from maritime.rl.generator_v4 import case,curriculum_case
from maritime.rl.generator import valid_start
from maritime.core import Vessel,wrap

class V4Tests(unittest.TestCase):
 def test_generator_diversity_bounds_and_late_traffic(self):
  counts=set();behaviors=set();late=0
  for seed in range(80):
   name,cfg=case(seed)
   self.assertEqual((name,cfg),case(seed));self.assertTrue(valid_start(cfg))
   m=cfg['generator_metadata'];counts.add(m['active_contacts']);behaviors.update(m['behaviors'])
   self.assertLessEqual(len(cfg['extras'])+1,8)
   late+=any(t>180 for t in m['nominal_encounter_times'])
   states=[Vessel(**v) for v in [cfg['target'],*cfg['extras']]]
   for c in cfg['maneuvers']:
    old=states[c['contact']]
    self.assertLessEqual(abs(wrap(c['heading']-old.heading)),.062)
    self.assertLessEqual(abs(c['speed']-old.speed),.27)
    states[c['contact']]=Vessel(old.x,old.y,c['heading'],c['speed'])
  self.assertEqual(counts,set(range(2,9)))
  self.assertEqual(behaviors,{'hold','scripted','cooperative','delayed'})
  self.assertGreater(late,65)
 def test_mixture_and_no_evaluation_seeds(self):
  levels=[curriculum_case(i,4)[1]['generator_metadata']['difficulty'] for i in range(200)]
  self.assertEqual(set(levels),set(range(5)))
  self.assertGreater(levels.count(4),130)
 def test_reactive_and_scripted_shared_physics(self):
  from maritime.rl.env import NavigationEnv,command
  from maritime.benchmark import run
  class Fixed:
   diagnostics={}
   def plan(self,own,target,goal,polygons=(),others=()):return (*command([.2,.8],own,goal),'test',False)
  for seed in (0,2,9):
   _,cfg=case(seed)
   env=NavigationEnv(config=cfg,limit=100);env.reset();frames=[]
   while not env.finished:frames.extend(env.step([.2,.8])[4]['transition_trace'])
   result=run('multi_crossing',config=cfg,limit=100,policy=Fixed())
   self.assertEqual([f['own'] for f in frames],[f['own'] for f in result['trace']])
   self.assertEqual([f['targets'] for f in frames],[f['targets'] for f in result['trace']])
 def test_reactive_traffic_uses_bounded_actions(self):
  from maritime.traffic import react
  from math import pi
  own=Vessel(0,0,0);target=Vessel(0,100,pi)
  new=react([target],own,['cooperative'])[0]
  self.assertLessEqual(abs(wrap(new.heading-target.heading)),.027)
  self.assertLess(new.speed,target.speed)
  self.assertEqual(react([target],own,['hold'])[0],target)
 def test_gym_v4(self):
  from gymnasium.utils.env_checker import check_env
  from maritime.rl.env import NavigationEnv
  env=NavigationEnv(generator='v4',reward_version='navigation',curriculum=True)
  env.curriculum_stage=4
  check_env(env,skip_render_check=True)

 def test_vectorized_monitor_matches_physics(self):
  from maritime.navigation_rules import predicted_clearance
  from maritime.core import advance_scene,Model
  for seed in range(10):
   _,cfg=case(seed)
   own=Vessel(**cfg['own']);contacts=[Vessel(**v) for v in [cfg['target'],*cfg['extras']]]
   expected=float('inf');state=own;traffic=contacts;course=own.heading+.5
   for _ in range(90):
    state,traffic,gaps=advance_scene(state,traffic,cfg['polygons'],course,2,Model())
    expected=min(expected,min(gaps.values()))
   self.assertAlmostEqual(expected,predicted_clearance(own,contacts,course,2,cfg['polygons'],Model()),places=8)
 def test_curriculum_readiness_and_deadline(self):
  from maritime.rl.curriculum_v4 import AdaptiveCurriculum
  from pathlib import Path
  from types import SimpleNamespace
  from stable_baselines3.common.vec_env import DummyVecEnv
  from stable_baselines3.common.monitor import Monitor
  from maritime.v5.env import V5Env
  for ready,step,reason in ((True,16384,'readiness'),(False,32768,'residence_deadline')):
   vector=DummyVecEnv([lambda:Monitor(V5Env())])
   env=vector.envs[0].unwrapped
   callback=AdaptiveCurriculum(Path('/tmp'))
   callback.model=SimpleNamespace(get_env=lambda:vector)
   callback.num_timesteps=step
   callback.recent.extend([(ready,not ready,not ready)]*60)
   callback.locals={'infos':[],'dones':[]}
   callback._on_step()
   self.assertEqual(env.curriculum_stage,1)
   self.assertEqual(callback.transitions[0]['reason'],reason)
   self.assertEqual(len(callback.recent),0)
   vector.close()
