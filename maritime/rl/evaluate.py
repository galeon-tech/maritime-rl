"""Compare a frozen PPO checkpoint and sampling planner on identical cases."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from .env import observe,command,generated_case
from .train import fingerprint
from ..benchmark import run,scenarios
from ..replay import write_replay


class PPOPlanner:
    def __init__(self,policy):
        self.policy=policy
        self.previous=np.zeros(2,dtype=np.float32)
        self.elapsed=0
        self.diagnostics={}
    def plan(self,own,target,goal,polygons=(),others=()):
        observation=observe(own,[target,*others],goal,polygons,self.previous,self.elapsed)
        action,_=self.policy.predict(observation,deterministic=True)
        course,speed=command(action,own,goal)
        self.previous=np.asarray(action,dtype=np.float32).copy()
        self.elapsed+=2
        self.diagnostics=dict(reason='ppo_unshielded',action=self.previous.tolist(),contacts=[],focus_contact=None)
        return course,speed,'ppo',False


def summarize(runs):
    reached=[r for r in runs if r['reached']]
    return dict(runs=len(runs),reached=len(reached),collisions=sum(r['collision'] for r in runs),
                margin_breaches=sum(r['margin_violation'] for r in runs),
                safe_completions=sum(r['reached'] and not r['margin_violation'] for r in runs),
                timeouts=sum(r['timeout'] for r in runs),
                worst_clearance_m=min(r['minimum_clearance_m'] for r in runs),
                mean_completion_seconds=sum(r['elapsed_s'] for r in reached)/len(reached) if reached else None,
                monitored_runs=sum(bool(r['rule_checks']) for r in runs),
                rule_proxy_failed_runs=sum(any(not value for value in r['rule_checks'].values()) for r in runs))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=Path('results/rl/first-ppo/policy.zip'))
    parser.add_argument('--output',type=Path,default=Path('results/rl/first-ppo/comparison.json'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    policy=PPO.load(args.checkpoint,device='cpu')
    cases=[dict(suite='canonical_regression',name=name,config=None) for name in scenarios()]
    cases.extend(dict(suite='unseen_seed',name=name,config=cfg,seed=seed)
                 for seed in range(1_000_000,1_000_020) for name,cfg in [generated_case(seed)])
    runs=[]
    for case in cases:
        for method in ('sampling','ppo'):
            result=run(case['name'],mode=method,config=case['config'],policy=PPOPlanner(policy) if method=='ppo' else None)
            result['suite']=case['suite'];result['evaluation_seed']=case.get('seed')
            runs.append(result)
            print(case['suite'],case.get('seed',case['name']),method,
                  'reached=',result['reached'],'collision=',result['collision'],'margin_breach=',result['margin_violation'],flush=True)
    report=dict(checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),fingerprint=fingerprint(),
                protocol='Final checkpoint, deterministic unshielded policy; 13 development presets plus 20 unseen seeds from the training distribution; one training seed, no tuning on evaluation.',
                suites={suite:{method:summarize([r for r in runs if r['suite']==suite and r['planner']==method])
                               for method in ('sampling','ppo')} for suite in ('canonical_regression','unseen_seed')},
                runs=[{k:v for k,v in r.items() if k!='trace'} for r in runs])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    args.output.with_name('traces.json').write_text(json.dumps(runs,allow_nan=False)+'\n')
    write_replay(runs,str(args.output.with_suffix('.html')))
    print(json.dumps(report['suites'],indent=2),flush=True)


if __name__=='__main__':main()
