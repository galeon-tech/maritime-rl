"""CPU PPO training: python -m maritime.rl.train --steps 200704 --seed 42."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import importlib.metadata
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import BaseCallback
from .env import NavigationEnv,GAMMA
from .history import History
from ..recording import engine_fingerprint


def fingerprint():
    digest=hashlib.sha256(engine_fingerprint().encode())
    for name in ('env.py','generator.py','curriculum.py','rules.py','generator_v4.py','curriculum_v4.py','train.py'):
        digest.update((Path(__file__).parent/name).read_bytes())
    digest.update((Path(__file__).parent.parent/'navigation_rules.py').read_bytes())
    return digest.hexdigest()


class Curriculum(BaseCallback):
    def _on_step(self):
        from .curriculum import stage_at
        for env in self.training_env.envs:env.unwrapped.curriculum_stage=stage_at(self.num_timesteps)
        return True


class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%16384==0:
            buffer=list(self.model.ep_info_buffer)
            print(json.dumps(dict(steps=self.num_timesteps,mean_recent_return=sum(e['r'] for e in buffer)/max(1,len(buffer)))),flush=True)
        return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=200704)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--output',type=Path,default=Path('results/rl/first-ppo'))
    parser.add_argument('--history',action='store_true',help='Record periodic checkpoints and sampled training episodes')
    parser.add_argument('--generator',choices=['v1','v2','v4'],default='v1')
    parser.add_argument('--v3',action='store_true',help='Revised rewards and fixed progressive curriculum')
    parser.add_argument('--navigation-rules',action='store_true',help='Opt-in expanded navigation reward with progressive curriculum; preserves V3')
    parser.add_argument('--v4',action='store_true',help='Sustained traffic, navigation rewards and adaptive mixed curriculum')
    args=parser.parse_args()
    if args.v4:
        args.generator='v4'
        args.navigation_rules=True
    progressive=args.v3 or args.navigation_rules
    reward_version='navigation' if args.navigation_rules else 'v3' if args.v3 else 'legacy'
    if (args.output/'policy.zip').exists(): parser.error('Output already contains a policy; select a new directory')
    if args.steps<1: parser.error('Positive step budget required')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    env=DummyVecEnv([lambda:Monitor(NavigationEnv(generator=args.generator,reward_version=reward_version,curriculum=progressive)) for _ in range(4)])
    env.seed(args.seed)
    model=PPO('MlpPolicy',env,device='cpu',seed=args.seed,learning_rate=3e-4,n_steps=512,batch_size=256,
              n_epochs=10,gamma=GAMMA,gae_lambda=.95,ent_coef=.005,policy_kwargs=dict(net_arch=[64,64]),verbose=0)
    model.set_logger(configure(str(args.output),['csv']))
    start=perf_counter()
    callbacks=[Progress()]
    if args.v4:
        from .curriculum_v4 import AdaptiveCurriculum
        callbacks.append(AdaptiveCurriculum(args.output))
    elif progressive:callbacks.append(Curriculum())
    if args.history:callbacks.append(History(args.output,interval=8192 if args.v4 else 16384,matched_step=200704 if progressive else None))
    model.learn(total_timesteps=args.steps,callback=callbacks)
    model.save(args.output/'policy')
    metadata=dict(curriculum_version='adaptive_mixed_v4' if args.v4 else 'fixed_v3' if progressive else None,reward_version=reward_version,curriculum=progressive,generator=args.generator,seed=args.seed,requested_steps=args.steps,actual_steps=model.num_timesteps,
                  elapsed_seconds=perf_counter()-start,device='cpu',training_case_seeds=[0,999999],
                  evaluation_case_seeds=[1000000,1000019],selection='Final checkpoint; no evaluation-based selection',
                  fingerprint=fingerprint(),checkpoint_sha256=hashlib.sha256((args.output/'policy.zip').read_bytes()).hexdigest(),
                  versions={n:importlib.metadata.version(n) for n in ('gymnasium','stable-baselines3','torch','numpy')},
                  hyperparameters=dict(n_envs=4,n_steps=512,batch_size=256,n_epochs=10,gamma=GAMMA,
                                       learning_rate=3e-4,gae_lambda=.95,ent_coef=.005,net_arch=[64,64]))
    (args.output/'training.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)
    env.close()


if __name__=='__main__': main()
