import unittest
from maritime.rl.generator import expanded_case,valid_start
from maritime.core import Vessel,apply_maneuvers,wrap

class GeneratorTests(unittest.TestCase):
 def test_reproducible_valid_diverse(self):
  counts=set();layouts=set();behaviors=set()
  for seed in range(150):
   name,cfg=expanded_case(seed)
   self.assertEqual((name,cfg),expanded_case(seed))
   self.assertTrue(valid_start(cfg))
   meta=cfg['generator_metadata'];counts.add(meta['active_contacts']);layouts.add(meta['layout']);behaviors.update(meta['behaviors'])
   contacts=[Vessel(**v) for v in [cfg['target'],*cfg['extras']]]
   for time in range(145):
    nxt=apply_maneuvers(contacts,cfg['maneuvers'],time)
    for a,b in zip(contacts,nxt):
     self.assertLessEqual(abs(wrap(a.heading-b.heading)),.076)
     self.assertLessEqual(abs(a.speed-b.speed),.38)
    contacts=nxt
  self.assertEqual(counts,set(range(7)))
  self.assertEqual(layouts,{'open','obstruction','passage'})
  self.assertEqual(behaviors,{'hold','yield_turn','turn','slow','stop','accelerate'})
 def test_v2_shared_trajectory(self):
  from maritime.rl.env import NavigationEnv,command
  from maritime.benchmark import run
  class Fixed:
   diagnostics={}
   def plan(self,own,target,goal,polygons=(),others=()):return (*command([.2,.8],own,goal),'test',False)
  _,cfg=expanded_case(18)
  env=NavigationEnv(config=cfg,limit=150);env.reset();frames=[]
  while not env.finished:frames.extend(env.step([.2,.8])[4]['transition_trace'])
  result=run('multi_crossing',config=cfg,limit=150,policy=Fixed())
  self.assertEqual([f['own'] for f in frames],[f['own'] for f in result['trace']])
  self.assertEqual([f['targets'] for f in frames],[f['targets'] for f in result['trace']])
