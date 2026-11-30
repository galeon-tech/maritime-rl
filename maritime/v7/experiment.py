"""Prespecified three-seed V7 versus matched filtered-training baseline."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from maritime.experiments.ablation import Curriculum
from maritime.rl.history import History
from maritime.v6.train import ParallelEnvs
from maritime.v6.evaluate import rollout
from maritime.v5.evaluate import load
from .env import V7Env
from .metrics import approaches,summarize

ARMS=['raw','filtered']; SEEDS=[42,43,44]

def fingerprint():
    names=['core.py','routing.py','traffic.py','planner.py','benchmark.py','navigation_rules.py','recording.py',
           'rl/env.py','rl/rules.py','rl/generator.py','rl/generator_v4.py','rl/curriculum_v4.py','rl/history.py',
           'v5/control.py','v5/encounters.py','v5/mission.py','v6/env.py','v6/control.py','v6/train.py',
           'experiments/ablation.py','v7/env.py','v7/experiment.py','v7/metrics.py']
    return {n:hashlib.sha256((Path('maritime')/n).read_bytes()).hexdigest() for n in names}

def make_env(shield):return Monitor(V7Env(curriculum=True,shield=shield))

def train(args):
    p=args.output;p.mkdir(parents=True,exist_ok=False);source=fingerprint()
    (p/'source-hashes.json').write_text(json.dumps(source,indent=2));torch.set_num_threads(1)
    env=ParallelEnvs([partial(make_env,args.arm=='filtered') for _ in range(4)],start_method='spawn');env.seed(args.seed)
    model=PPO('MlpPolicy',env,device='cpu',seed=args.seed,n_steps=512,batch_size=256,gamma=.995,policy_kwargs=dict(net_arch=[128,128]))
    model.set_logger(configure(str(p),['csv']));start=perf_counter()
    try:
        model.learn(args.steps,callback=[Curriculum(p,True),History(p,interval=16384,matched_step=200704)])
        model.save(p/'policy');assert fingerprint()==source
        (p/'training.json').write_text(json.dumps(dict(version='v7',arm=args.arm,seed=args.seed,steps=model.num_timesteps,
            shield=args.arm=='filtered',elapsed_seconds=perf_counter()-start,selection='Final prespecified checkpoint; no outcome-based selection',
            rehearsal='60% current stage; 20% clear; 20% other earlier stages (clear at stage 1)',
            hyperparameters=dict(n_envs=4,n_steps=512,batch_size=256,n_epochs=10,gamma=.995,learning_rate=.0003,gae_lambda=.95,ent_coef=0,net_arch=[128,128]),
            checkpoint_sha256=hashlib.sha256((p/'policy.zip').read_bytes()).hexdigest()),indent=2))
    finally:env.close()


def eval_job(job):
    arm,seed,path,case,shield=job;torch.set_num_threads(1)
    r=rollout(load(path),case['config'],shield,case['name']);r['approaches']=approaches(r.pop('trace'))
    r.update(arm=arm,seed=seed,case_id=case['id'],suite=case['suite'],shield=shield)
    return r

def evaluate(root,manifest):
    cases=json.loads((root/'cases.json').read_text());cache=root/'evaluation';cache.mkdir(exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for arm in ARMS:
            for seed in SEEDS:
                dest=cache/f'{arm}-{seed}.json';path=root/arm/f'seed-{seed}'/'policy.zip'
                if dest.exists():rows.extend(json.loads(dest.read_text()));continue
                jobs=[(arm,seed,str(path),c,s) for c in cases for s in [False,True]];batch=[]
                for i,r in enumerate(pool.map(eval_job,jobs,chunksize=1)):
                    batch.append(r)
                    if (i+1)%50==0:print(f'Evaluation {arm} seed {seed}: {i+1}/226',flush=True)
                tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(batch));tmp.replace(dest);rows.extend(batch)
    summary={suite:{arm:{mode:{str(seed):summarize([r for r in rows if r['arm']==arm and r['seed']==seed and r['shield']==shield and (suite=='all' or (r['suite']!='stress' if suite=='existing' else r['suite']=='stress'))]) for seed in SEEDS} for mode,shield in [('raw',False),('filtered',True)]} for arm in ARMS} for suite in ['all','existing','stress']}
    (root/'report.json').write_text(json.dumps(dict(manifest=manifest,summary=summary,checkpoint_sha256={a:{str(s):hashlib.sha256((root/a/f'seed-{s}'/'policy.zip').read_bytes()).hexdigest() for s in SEEDS} for a in ARMS}),indent=2))
    print('V7 evaluation complete',flush=True)


def run(args):
    root=args.output
    if root.exists():
        m=json.loads((root/'manifest.json').read_text());assert m['source']==fingerprint()
    else:
        root.mkdir(parents=True);cases=[]
        for path in ['results/rl/version-comparison/cases.json','results/rl/v4-comparison/stress-cases.json']:cases.extend(json.loads(Path(path).read_text()))
        assert len(cases)==113 and len({c['id'] for c in cases})==113
        text=json.dumps(cases,sort_keys=True);(root/'cases.json').write_text(text)
        m=dict(steps=args.steps,seeds=SEEDS,arms=ARMS,source=fingerprint(),case_sha256=hashlib.sha256(text.encode()).hexdigest(),
               scope='Matched V6 action space, rewards, readiness gate, rehearsal and PPO settings. Only training overrides differ. Final checkpoints, three paired seeds, previously inspected regression cases; not a fresh holdout. Seed 42 is the prespecified default movie, not a selected winner.',
               clearance='Swept hull-to-hull/obstacle clearance: <30m proximity, <20m margin breach, <=0 collision. Entry counts are per contact; durations count any contact once per simulated second. Thresholds are research choices.')
        (root/'manifest.json').write_text(json.dumps(m,indent=2))
    jobs=[(a,s) for s in SEEDS for a in ARMS];active=[]
    while jobs or active:
        while jobs and len(active)<2:
            a,s=jobs.pop(0);p=root/a/f'seed-{s}'
            if (p/'training.json').exists():continue
            if p.exists():raise RuntimeError(f'Incomplete run retained: {p}')
            p.parent.mkdir(exist_ok=True);log=(p.parent/f'seed-{s}.log').open('w')
            proc=subprocess.Popen([sys.executable,'-m','maritime.v7.experiment','train','--arm',a,'--seed',str(s),'--steps',str(m['steps']),'--output',str(p)],stdout=log,stderr=subprocess.STDOUT)
            active.append((proc,log,a,s));print(f'Started {a} seed {s}',flush=True)
        for item in list(active):
            proc,log,a,s=item
            try:code=proc.wait(timeout=1)
            except subprocess.TimeoutExpired:continue
            log.close();active.remove(item)
            if code:raise RuntimeError(f'Failed {a} seed {s}; see log')
            print(f'Finished {a} seed {s}',flush=True)
    evaluate(root,m)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['run','train']);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=602112);p.add_argument('--seed',type=int,default=42);p.add_argument('--arm',choices=ARMS,default='raw');a=p.parse_args()
    if a.steps<2048 or a.steps%2048:p.error('Use a positive multiple of 2048')
    (run if a.command=='run' else train)(a)
if __name__=='__main__':main()
