from random import Random
import gymnasium as gym
from maritime.v6.env import V6Env
from maritime.rl.generator_v4 import case


def rehearsal_level(seed, stage):
    if not 0 <= stage <= 4: raise ValueError('Unknown curriculum stage')
    if stage == 0: return 0
    rng=Random(seed); draw=rng.random()
    if draw < .2: return 0
    if draw < .4: return rng.randrange(1,stage) if stage>1 else 0
    return stage


class V7Env(V6Env):
    def reset(self, *, seed=None, options=None):
        if self.fixed_config is not None or (options and 'config' in options) or not self.curriculum:
            return super().reset(seed=seed,options=options)
        gym.Env.reset(self,seed=seed)
        case_seed=int(self.np_random.integers(0,1_000_000))
        _,cfg=case(case_seed,rehearsal_level(case_seed,self.curriculum_stage))
        observation,info=super().reset(options=dict(config=cfg))
        self.case_seed=case_seed;info['case_seed']=case_seed
        return observation,info
