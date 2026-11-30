"""Paired-seed screening of action representation, overrides and promotion gates."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from maritime.rl.curriculum_v4 import MIN_STEPS, MAX_STEPS
from maritime.rl.history import History
from maritime.v5.env import V5Env
from maritime.v6.env import V6Env
from maritime.v6.train import ParallelEnvs
from maritime.v5.evaluate import load, rollout as rollout5, summarize
from maritime.v6.evaluate import rollout as rollout6

ARMS = {
    'a_v5_filtered_bounded': dict(actions='v5', shield=True, gated=False),
    'b_v6_filtered_bounded': dict(actions='v6', shield=True, gated=False),
    'c_v6_raw_bounded': dict(actions='v6', shield=False, gated=False),
    'd_v6_raw_gated': dict(actions='v6', shield=False, gated=True),
}
PAIRS = dict(action_space=('a_v5_filtered_bounded','b_v6_filtered_bounded'),
             remove_overrides=('b_v6_filtered_bounded','c_v6_raw_bounded'),
             readiness_gate=('c_v6_raw_bounded','d_v6_raw_gated'))


def promotion(stage, elapsed, recent, gated):
    if stage >= 4: return None
    n=max(1,len(recent))
    arrival=sum(r[0] for r in recent)/n
    collision=sum(r[1] for r in recent)/n
    safe=sum(r[0] and not r[2] for r in recent)/n
    ready=len(recent)>=60 and arrival>=.75 and collision<=.1 and safe>=.6
    if elapsed>=MIN_STEPS[stage] and ready: return 'readiness'
    if not gated and elapsed>=MAX_STEPS[stage]: return 'residence_deadline'
    return None


class Curriculum(BaseCallback):
    def __init__(self, directory, gated):
        super().__init__(); self.directory=directory; self.gated=gated
        self.stage=0; self.entered=0; self.recent=deque(maxlen=100); self.transitions=[]
    def _on_step(self):
        for info,done in zip(self.locals['infos'],self.locals['dones']):
            if done and info.get('curriculum_difficulty')==self.stage:
                self.recent.append((info['reached'],info['collision'],info['margin_violation']))
        reason=promotion(self.stage,self.num_timesteps-self.entered,self.recent,self.gated)
        if reason:
            n=len(self.recent)
            row=dict(step=self.num_timesteps,from_stage=self.stage,to_stage=self.stage+1,reason=reason,
                     episodes=n,arrival=sum(r[0] for r in self.recent)/max(1,n),
                     collision=sum(r[1] for r in self.recent)/max(1,n),
                     safe=sum(r[0] and not r[2] for r in self.recent)/max(1,n))
            self.transitions.append(row); print(json.dumps(row),flush=True)
            self.stage+=1; self.entered=self.num_timesteps; self.recent.clear()
            self.training_env.env_method('set_wrapper_attr','curriculum_stage',self.stage)
        return True
    def _on_training_end(self):
        (self.directory/'curriculum.json').write_text(json.dumps(dict(gated=self.gated,stage=self.stage,transitions=self.transitions),indent=2))


def make_env(actions,shield):
    return Monitor((V5Env if actions=='v5' else V6Env)(shield=shield,curriculum=True))


def fingerprint():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('maritime').rglob('*.py'))}


def train(args):
    directory=args.output
    directory.mkdir(parents=True,exist_ok=False)
    arm=ARMS[args.arm]; torch.set_num_threads(1)
    source=fingerprint()
    (directory/'source-hashes.json').write_text(json.dumps(source,indent=2))
    env=ParallelEnvs([partial(make_env,arm['actions'],arm['shield']) for _ in range(4)],start_method='spawn')
    env.seed(args.seed)
    policy=PPO('MlpPolicy',env,seed=args.seed,device='cpu',n_steps=512,batch_size=256,gamma=.995,
               policy_kwargs=dict(net_arch=[128,128]))
    policy.set_logger(configure(str(directory),['csv']))
    started=perf_counter()
    try:
        policy.learn(args.steps,callback=[Curriculum(directory,arm['gated']),History(directory,interval=32768,matched_step=200704)])
        policy.save(directory/'policy')
        assert fingerprint()==source,'Training source changed during experiment'
        metadata=dict(arm=args.arm,**arm,seed=args.seed,steps=policy.num_timesteps,elapsed_seconds=perf_counter()-started,
                      checkpoint_sha256=hashlib.sha256((directory/'policy.zip').read_bytes()).hexdigest(),
                      selection='Final checkpoint at prespecified budget; no evaluation-based selection',
                      hyperparameters=dict(n_envs=4,n_steps=512,batch_size=256,n_epochs=10,gamma=.995,learning_rate=3e-4,gae_lambda=.95,ent_coef=0,net_arch=[128,128]))
        (directory/'training.json').write_text(json.dumps(metadata,indent=2))
        print(json.dumps(metadata),flush=True)
    finally: env.close()


def eval_job(job):
    arm,seed,path,case,shield=job
    torch.set_num_threads(1)
    result=(rollout5 if ARMS[arm]['actions']=='v5' else rollout6)(load(path),case['config'],shield,case['name'])
    result.pop('trace')
    result.update(arm=arm,seed=seed,case_id=case['id'],suite=case['suite'],shield=shield)
    return result


def evaluate(root,manifest):
    cases=json.loads((root/'cases.json').read_text()); rows=[]
    cache=root/'evaluation';cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        for arm in ARMS:
            for seed in manifest['seeds']:
                dest=cache/f'{arm}-{seed}.json'
                if dest.exists():
                    rows.extend(json.loads(dest.read_text()));continue
                path=str(root/arm/f'seed-{seed}'/'policy.zip')
                jobs=[(arm,seed,path,c,shield) for c in cases for shield in [False,True]]
                batch=[]
                for i,row in enumerate(executor.map(eval_job,jobs,chunksize=1)):
                    batch.append(row)
                    if (i+1)%50==0:print(f'Evaluate {arm} seed {seed}: {i+1}/{len(jobs)}',flush=True)
                dest.write_text(json.dumps(batch));rows.extend(batch)
    summary={}
    for suite in ['all','existing','stress']:
        summary[suite]={}
        for arm in ARMS:
            summary[suite][arm]={}
            for shield in [False,True]:
                summary[suite][arm]['filtered' if shield else 'raw']={str(seed):summarize([r for r in rows if r['arm']==arm and r['seed']==seed and r['shield']==shield and (suite=='all' or (r['suite']!='stress' if suite=='existing' else r['suite']=='stress'))]) for seed in manifest['seeds']}
    metrics=['arrivals','collisions','safe_arrivals','timeouts','rule_flagged_runs']
    effects={suite:{pair:{mode:{metric:[summary[suite][b][mode][str(seed)][metric]-summary[suite][a][mode][str(seed)][metric] for seed in manifest['seeds']] for metric in metrics} for mode in ['raw','filtered']} for pair,(a,b) in PAIRS.items()} for suite in summary}
    (root/'report.json').write_text(json.dumps(dict(manifest=manifest,summary=summary,paired_deltas=effects),indent=2))
    print('All evaluations complete',flush=True)


def run(args):
    root=args.output
    if root.exists():
        manifest=json.loads((root/'manifest.json').read_text())
        assert manifest['source']==fingerprint(),'Source changed; do not mix experiments'
    else:
        root.mkdir(parents=True)
        cases=[]
        for p in ['results/rl/version-comparison/cases.json','results/rl/v4-comparison/stress-cases.json']:
            cases.extend(json.loads(Path(p).read_text()))
        assert len(cases)==113 and len({c['id'] for c in cases})==113
        text=json.dumps(cases,sort_keys=True);(root/'cases.json').write_text(text)
        manifest=dict(arms=ARMS,pairs=PAIRS,seeds=[42,43,44],steps=args.steps,source=fingerprint(),
                      case_sha256=hashlib.sha256(text.encode()).hexdigest(),
                      scope='Prespecified screening; final checkpoints; identical regression scenarios, not fresh holdouts. Three paired seeds, not full factorial. Adaptive stage progression is a mediator; scenario seed streams are equal, exact training scenes need not match. Intervention penalty remains conditional on overrides. No reward retuning.')
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    # Two runs at once, four environment workers each. Stable pairing by seed.
    jobs=[(arm,seed) for seed in manifest['seeds'] for arm in ARMS]
    active=[]
    while jobs or active:
        while jobs and len(active)<2:
            arm,seed=jobs.pop(0);directory=root/arm/f'seed-{seed}'
            if (directory/'training.json').exists():continue
            if directory.exists():raise RuntimeError(f'Incomplete run retained at {directory}; investigate before retry')
            directory.parent.mkdir(exist_ok=True)
            log=(directory.parent/f'seed-{seed}.log').open('w')
            p=subprocess.Popen([sys.executable,'-m','maritime.experiments.ablation','train','--arm',arm,'--seed',str(seed),'--steps',str(manifest['steps']),'--output',str(directory)],stdout=log,stderr=subprocess.STDOUT)
            active.append((p,log,arm,seed));print(f'Started {arm} seed {seed}',flush=True)
        for item in list(active):
            p,log,arm,seed=item
            try:code=p.wait(timeout=1)
            except subprocess.TimeoutExpired:continue
            log.close();active.remove(item)
            if code:raise RuntimeError(f'{arm} seed {seed} failed: {code}')
            print(f'Finished {arm} seed {seed}',flush=True)
    evaluate(root,manifest)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','run']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=200704);p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.steps<2048 or args.steps%2048:p.error('Budget must be a positive multiple of 2048')
    if args.command=='train' and not args.arm:p.error('Training requires --arm')
    (train if args.command=='train' else run)(args)
if __name__=='__main__':main()
