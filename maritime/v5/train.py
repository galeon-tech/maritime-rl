"""Explicit opt-in V5 training entry point. Never invoked by implementation tests."""
import argparse,json,hashlib
from pathlib import Path
import torch
from time import perf_counter
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
from stable_baselines3.common.logger import configure
from ..rl.curriculum_v4 import AdaptiveCurriculum
from ..rl.history import History
from ..rl.train import Progress
from .env import V5Env,V5_OBS_SIZE


class ParallelEnvs(SubprocVecEnv):
    """Keep DummyVecEnv's reward dtype as well as its environment ordering."""
    def step_wait(self):
        observations,rewards,dones,infos=super().step_wait()
        return observations,rewards.astype('float32'),dones,infos


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',required=True,type=int)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,choices=(1,4),default=1,help='Same four environments, sequential or parallel execution')
    args=parser.parse_args()
    if args.steps<1:parser.error('Positive training budget required')
    if args.output.exists():parser.error('Use a new directory; all previous artifacts are preserved')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    factories=[lambda:Monitor(V5Env(curriculum=True)) for _ in range(4)]
    env=DummyVecEnv(factories) if args.workers==1 else ParallelEnvs(factories,start_method='spawn')
    env.seed(args.seed)
    policy=PPO('MlpPolicy',env,seed=args.seed,device='cpu',n_steps=512,batch_size=256,gamma=.995,policy_kwargs=dict(net_arch=[128,128]))
    policy.set_logger(configure(str(args.output),['csv']))
    started=perf_counter()
    policy.learn(args.steps,callback=[Progress(),AdaptiveCurriculum(args.output),History(args.output,interval=8192,matched_step=200704)])
    policy.save(args.output/'policy')
    from ..recording import engine_fingerprint
    source=hashlib.sha256(engine_fingerprint().encode())
    for path in sorted(Path(__file__).parent.glob('*.py')):
        source.update(path.name.encode());source.update(path.read_bytes())
    for name in ('env.py','generator_v4.py','generator.py','curriculum_v4.py','history.py'):
        source.update((Path(__file__).parent.parent/'rl'/name).read_bytes())
    metadata=dict(source_sha256=source.hexdigest(),version='v5',observation_size=V5_OBS_SIZE,actions='categorical course offsets and speeds; no clipping',steps=policy.num_timesteps,seed=args.seed,shield=True,
                  workers=args.workers,elapsed_seconds=perf_counter()-started,selection='Final checkpoint; no evaluation-based selection',
                  hyperparameters=dict(n_envs=4,n_steps=512,batch_size=256,n_epochs=10,gamma=.995,learning_rate=3e-4,gae_lambda=.95,ent_coef=0,net_arch=[128,128]),
                  deadline='scenario route / reference speed * 1.8 + startup and traffic allowances',
                  checkpoint_sha256=hashlib.sha256((args.output/'policy.zip').read_bytes()).hexdigest())
    (args.output/'training.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata),flush=True)
    env.close()
if __name__=='__main__':main()
