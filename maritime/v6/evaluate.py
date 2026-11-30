"""Frozen paired raw/filtered evaluation; same cases and deadline for every policy."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from .env import V6Env, V6_OBS_SIZE
from ..v5.encounters import FLAGS
from ..core import Vessel, clip, wrap


def rollout(policy, config, shield=True, name='evaluation'):
    """Use the exact training transition, also returning the standard UI replay schema."""
    env=V6Env(config=config,shield=shield)
    observation,info=env.reset();budget=info['mission_budget'];trace=[];reward=Counter();proposed=Counter();executed=Counter()
    interventions=infeasible=0;events=[];active=set()
    while not env.finished:
        previous=env.own
        action,_=policy.predict(observation,deterministic=True)
        observation,_,_,_,info=env.step(action)
        reward.update(info['reward_terms']);d=info['decision']
        proposed.update(d['proposed']['violations']);executed.update(d['executed']['violations'])
        interventions+=d['intervened'];infeasible+=d['infeasible']
        course,speed=d['executed']['course'],d['executed']['speed']
        for frame in info['transition_trace']:
            nearest=min(frame['clearances_m'],key=frame['clearances_m'].get)
            gap=frame['clearances_m'][nearest];time=len(trace)+1
            current={(kind,contact) for contact,distance in frame['clearances_m'].items()
                     for kind,threshold in [('near_miss',30),('margin_breach',20),('collision',0)]
                     if distance<threshold or (kind=='collision' and distance<=0)}
            events.extend(dict(time=time,kind=kind,contact=contact,clearance_m=frame['clearances_m'][contact]) for kind,contact in sorted(current-active))
            active=current
            trace.append(dict(time=time,own=frame['own'],target=frame['targets'][0],targets=frame['targets'],
                course=course,speed=speed,role='v6 filtered' if d['intervened'] else 'v6 policy',infeasible=d['infeasible'],
                clearance_m=gap,nearest_contact=nearest,clearances_m=frame['clearances_m'],
                steering_command=clip(1.5*wrap(course-previous.heading)-.8*previous.yaw_rate,-env.model.max_steering,env.model.max_steering),
                acceleration_command=clip(speed-previous.speed,-env.model.deceleration,env.model.acceleration),
                action=action.tolist(),decision=dict(reason='v6_filtered' if d['intervened'] else 'v6_policy',contacts=[],focus_contact=None,v5=d)))
            previous=Vessel(**frame['own'])
    summary=dict(enabled=shield,interventions=interventions,infeasible_decisions=infeasible,
                 proposed_violations=dict(proposed),executed_violations=dict(executed))
    result=dict(policy_version='v6',scenario=name,planner='ppo',evaluation_protocol='v5',mission_budget=budget,safety_filter=summary,
                initial=config['own'],initial_target=config['target'],initial_targets=[config['target'],*config.get('extras',[])],
                goal=config['goal'],polygons=config.get('polygons',[]),model=asdict(env.model),margin_m=env.margin,
                reached=info['reached'],collision=info['collision'],timeout=info['deadline'],
                elapsed_s=env.elapsed,termination_reason=info['termination_reason'],minimum_clearance_m=env.minimum,
                margin_violation=env.minimum<env.margin,infeasible_replans=infeasible,
                rule_checks={flag:executed[flag]==0 for flag in FLAGS},
                monitor_scope='V5 executed-command/forecast checks; absence of flags is not a compliance pass',
                reward_terms=dict(reward),trace=trace,events=events,near_miss_entries=sum(e['kind']=='near_miss' for e in events),
                replay_input=dict(name=name,mode='ppo',config=config,evaluation_protocol='v5',shield=shield))
    env.close()
    return result

from ..v5.evaluate import load, summarize, rollout as v5_rollout


def evaluate_job(job):
    case,version,path,shield,cache=job
    if cache.exists():
        with gzip.open(cache,'rt') as stream:return json.load(stream)
    result=(rollout if version=='v6' else v5_rollout)(load(path),case['config'],shield,case['name'])
    result.update(case_id=case['id'],suite=case['suite'],group=case.get('group'),method=version,shield=shield)
    temporary=cache.with_suffix('.tmp')
    with gzip.open(temporary,'wt') as stream:json.dump(result,stream,allow_nan=False)
    temporary.replace(cache)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--baseline',type=Path,default=Path('results/rl/aligned-ppo/policy.zip'))
    parser.add_argument('--cases',required=True,type=Path,nargs='+')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    traces=args.output.with_suffix('.traces.jsonl.gz')
    if args.output.exists() or traces.exists():parser.error('Choose new output paths')
    from gymnasium.spaces import Discrete,MultiDiscrete
    from .control import ACTION_COUNT
    paths={'v5':args.baseline,'v6':args.checkpoint}
    for version,path in paths.items():
        p=load(str(path));space=p.action_space
        valid=isinstance(space,Discrete) and space.n==ACTION_COUNT if version=='v6' else isinstance(space,MultiDiscrete) and tuple(space.nvec)==(12,6)
        if p.observation_space.shape!=(V6_OBS_SIZE,) or not valid:parser.error(f'Invalid {version} checkpoint contract')
    cases=[c for path in args.cases for c in json.loads(path.read_text())]
    if len({c['id'] for c in cases})!=len(cases):parser.error('Case IDs must be unique')
    hashes={v:hashlib.sha256(p.read_bytes()).hexdigest() for v,p in paths.items()}
    from ..recording import engine_fingerprint
    source=hashlib.sha256(engine_fingerprint().encode())
    root=Path(__file__).parent.parent
    for name in ['rl/env.py','v5/control.py','v5/env.py','v5/encounters.py','v5/mission.py','v5/evaluate.py','v6/env.py','v6/control.py','v6/evaluate.py']:
        source.update(name.encode());source.update((root/name).read_bytes())
    fingerprint=source.hexdigest()
    cache=args.output.parent/'cache';cache.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for c in cases:
        for shield in [False,True]:
            for version,path in paths.items():
                key=hashlib.sha256(json.dumps(dict(case=c,shield=shield,version=version,checkpoint=hashes[version],source=fingerprint),sort_keys=True).encode()).hexdigest()
                jobs.append((c,version,str(path),shield,cache/f'{key}.json.gz'))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor,gzip.open(traces,'wt') as stream:
        for i,result in enumerate(executor.map(evaluate_job,jobs,chunksize=1)):
            stream.write(json.dumps(result,allow_nan=False)+'\n')
            rows.append({k:v for k,v in result.items() if k!='trace'})
            if (i+1)%20==0:print(f'Evaluated {i+1}/{len(jobs)} V5/V6 runs',flush=True)
    summary={}
    for suite in ['all','existing',*sorted({c['suite'] for c in cases})]:
        selected=[r for r in rows if suite=='all' or (r['suite']!='stress' if suite=='existing' else r['suite']==suite)]
        summary[suite]={f'{v}_{"filtered" if sh else "raw"}':summarize([r for r in selected if r['method']==v and r['shield']==sh]) for v in paths for sh in [False,True]}
    report=dict(protocol='Same frozen cases, dynamics, V5 safety rewards/checks, filter and scenario deadlines. Checkpoint steps and seeds are recorded separately; no outcome-based selection. V6 uses joint exact-hold/fine-course actions and trains without overrides; V5 trained filtered. Two changes, not a single-factor ablation. Previously inspected regression suites, not fresh holdouts. No legal certification.',training_steps={v:load(str(p)).num_timesteps for v,p in paths.items()},training_seeds={v:load(str(p)).seed for v,p in paths.items()},checkpoint_sha256=hashes,case_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.cases},source_sha256=fingerprint,summary=summary,runs=rows)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({s:summary[s] for s in ['existing','stress']},indent=2),flush=True)

if __name__=='__main__':main()
