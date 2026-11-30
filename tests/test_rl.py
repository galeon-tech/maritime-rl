import unittest
try:
    import gymnasium
    import numpy as np
except ImportError:
    gymnasium=None

@unittest.skipIf(gymnasium is None,'Install the optional rl dependencies')
class RLTests(unittest.TestCase):
    def test_gym_contract_and_seed(self):
        from gymnasium.utils.env_checker import check_env
        from maritime.rl.env import NavigationEnv
        env=NavigationEnv()
        check_env(env,skip_render_check=True)
        a,_=env.reset(seed=17);x=env.step(np.array([.2,.8],dtype=np.float32))
        b,_=env.reset(seed=17);y=env.step(np.array([.2,.8],dtype=np.float32))
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(x[0],y[0])
        self.assertEqual(x[1:],y[1:])

    def test_shared_benchmark_trajectory(self):
        from maritime.rl.env import NavigationEnv,command
        from maritime.benchmark import run,scenario_config
        class Fixed:
            diagnostics={}
            def plan(self,own,target,goal,polygons=(),others=()):
                return (*command([.3,.7],own,goal),'test',False)
        cfg=scenario_config('multi_crossing')
        env=NavigationEnv(config=cfg,limit=10);env.reset()
        frames=[]
        for _ in range(5): frames.extend(env.step([.3,.7])[4]['transition_trace'])
        baseline=run('multi_crossing',limit=10,config=cfg,policy=Fixed())
        for a,b in zip(frames,baseline['trace']):
            self.assertEqual(a['own'],b['own']);self.assertEqual(a['targets'],b['targets'])
            self.assertEqual(a['clearances_m'],b['clearances_m'])

    def test_termination_and_truncation(self):
        from maritime.rl.env import NavigationEnv
        from maritime.benchmark import scenario_config
        env=NavigationEnv(config=scenario_config('clear'),limit=1);env.reset()
        _,reward,terminated,truncated,info=env.step([0,1])
        self.assertFalse(terminated);self.assertTrue(truncated)
        self.assertAlmostEqual(reward,sum(info['reward_terms'].values()))
        with self.assertRaises(RuntimeError):env.step([0,1])
        cfg=scenario_config('clear');cfg['target'].update(x=0,y=0)
        env=NavigationEnv(config=cfg);env.reset()
        _,_,terminated,truncated,info=env.step([0,1])
        self.assertTrue(terminated);self.assertFalse(truncated);self.assertTrue(info['collision'])
        cfg=scenario_config('clear');cfg['goal']['y']=5
        env=NavigationEnv(config=cfg);env.reset()
        _,_,terminated,truncated,info=env.step([0,1])
        self.assertTrue(terminated);self.assertFalse(truncated);self.assertTrue(info['reached'])

    def test_bounds_and_actions(self):
        from maritime.rl.env import NavigationEnv
        env=NavigationEnv();env.reset(seed=2)
        for action in [[float('nan'),0],[0],[0,0,0]]:
            with self.assertRaises(ValueError):env.step(action)
        observation,*_=env.step([100,-100])
        self.assertTrue(env.observation_space.contains(observation))

    def test_scripted_traffic_observation_timing(self):
        from maritime.rl.env import NavigationEnv,command
        from maritime.benchmark import run,scenario_config
        class Fixed:
            diagnostics={}
            def plan(self,own,target,goal,polygons=(),others=()):
                return (*command([0,1],own,goal),'test',False)
        env=NavigationEnv(config=scenario_config('traffic_turn'),limit=24);env.reset()
        frames=[]
        for i in range(12):
            frames.extend(env.step([0,1])[4]['transition_trace'])
            if i==9:self.assertEqual(env.contacts[0].speed,3)
        baseline=run('traffic_turn',limit=24,policy=Fixed())
        for a,b in zip(frames,baseline['trace']):
            self.assertEqual(a['own'],b['own']);self.assertEqual(a['targets'],b['targets'])
