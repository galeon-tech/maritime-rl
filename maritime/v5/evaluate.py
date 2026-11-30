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
from .env import V5Env, V5_OBS_SIZE
from .encounters import FLAGS
from ..core import Vessel, clip, wrap


def rollout(policy, config, shield=True, name='evaluation'):
    """Use the exact training transition, also returning the standard UI replay schema."""
    env=V5Env(config=config,shield=shield)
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
                course=course,speed=speed,role='v5 filtered' if d['intervened'] else 'v5 policy',infeasible=d['infeasible'],
                clearance_m=gap,nearest_contact=nearest,clearances_m=frame['clearances_m'],
                steering_command=clip(1.5*wrap(course-previous.heading)-.8*previous.yaw_rate,-env.model.max_steering,env.model.max_steering),
                acceleration_command=clip(speed-previous.speed,-env.model.deceleration,env.model.acceleration),
                action=action.tolist(),decision=dict(reason='v5_filtered' if d['intervened'] else 'v5_policy',contacts=[],focus_contact=None,v5=d)))
            previous=Vessel(**frame['own'])
    summary=dict(enabled=shield,interventions=interventions,infeasible_decisions=infeasible,
                 proposed_violations=dict(proposed),executed_violations=dict(executed))
    result=dict(scenario=name,planner='ppo',evaluation_protocol='v5',mission_budget=budget,safety_filter=summary,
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


@lru_cache(maxsize=5)
def load(path):
    torch.set_num_threads(1)
    return PPO.load(path,device='cpu')


def evaluate_job(job):
    case,method,path,shield,cache=job
    if cache.exists():
        with gzip.open(cache,'rt') as stream:return json.load(stream)
    model=load(path)
    if method=='v5':
        result=rollout(model,case['config'],shield,case['name'])
    else:
        from ..rl.evaluate import PPOPlanner
        from ..benchmark import run
        from .mission import mission_budget
        from .adapter import AuditedPlanner,annotate
        budget=mission_budget(case['config'])
        audited=AuditedPlanner(PPOPlanner(model),shield=shield)
        result=run(case['name'],mode='ppo',config=case['config'],policy=audited,limit=budget['seconds'])
        annotate(result,audited,budget)
    result=dict(result,case_id=case['id'],suite=case['suite'],group=case.get('group'),method=method,shield=shield)
    temporary=cache.with_suffix('.tmp')
    with gzip.open(temporary,'wt') as stream:json.dump(result,stream,allow_nan=False)
    temporary.replace(cache)
    return result


def summarize(rows):
    arrived=[r for r in rows if r['reached']]
    proposed=Counter();executed=Counter()
    for row in rows:
        proposed.update(row['safety_filter']['proposed_violations']);executed.update(row['safety_filter']['executed_violations'])
    return dict(cases=len(rows),arrivals=len(arrived),collisions=sum(r['collision'] for r in rows),
        timeouts=sum(r['timeout'] for r in rows),margin_breaches=sum(r['margin_violation'] for r in rows),
        safe_arrivals=sum(r['reached'] and not r['margin_violation'] for r in rows),
        rule_flagged_runs=sum(any(not v for v in r['rule_checks'].values()) for r in rows),
        proposed_rule_counts=dict(proposed),executed_rule_counts=dict(executed),
        interventions=sum(r['safety_filter']['interventions'] for r in rows),
        infeasible_decisions=sum(r['safety_filter']['infeasible_decisions'] for r in rows),
        worst_clearance_m=min(r['minimum_clearance_m'] for r in rows),
        mean_arrival_seconds=sum(r['elapsed_s'] for r in arrived)/len(arrived) if arrived else None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--cases',required=True,type=Path,nargs='+')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--include-legacy',action='store_true')
    parser.add_argument('--legacy-only',action='store_true',help='Prepare frozen baseline results while V5 trains')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    traces=args.output.with_suffix('.traces.jsonl.gz')
    if args.output.exists() or traces.exists():parser.error('Choose new output paths; previous comparisons are preserved')
    model=load(str(args.checkpoint))
    from gymnasium.spaces import MultiDiscrete
    from .control import ACTION_SHAPE
    if model.observation_space.shape!=(V5_OBS_SIZE,) or not isinstance(model.action_space,MultiDiscrete) or tuple(model.action_space.nvec)!=ACTION_SHAPE:parser.error('Checkpoint is not a V5 policy')
    cases=[case for path in args.cases for case in json.loads(path.read_text())]
    if len({c['id'] for c in cases})!=len(cases):parser.error('Case IDs must be unique')
    paths={'v5':args.checkpoint}
    if args.include_legacy or args.legacy_only:
        from ..rl.catalog import ROOT
        paths={**{k:ROOT/v/'policy.zip' for k,v in {'v1':'first-ppo','v2':'expanded-ppo','v3':'curriculum-ppo','v4':'sustained-ppo'}.items()},**paths}
    if args.legacy_only:del paths['v5']
    checkpoint_hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    from ..recording import engine_fingerprint
    source=hashlib.sha256(engine_fingerprint().encode())
    for path in [*sorted(Path(__file__).parent.glob('*.py')),Path(__file__).parent.parent/'rl'/'env.py',Path(__file__).parent.parent/'rl'/'evaluate.py']:
        source.update(path.read_bytes())
    fingerprint=source.hexdigest()
    cache=args.output.parent/'cache';cache.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for case in cases:
        for shield in (False,True):
            for method,path in paths.items():
                identity=hashlib.sha256(json.dumps(dict(case=case,shield=shield,method=method,checkpoint=checkpoint_hashes[method],source=fingerprint),sort_keys=True).encode()).hexdigest()
                jobs.append((case,method,str(path),shield,cache/f'{identity}.json.gz'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as executor,gzip.open(traces,'wt') as stream:
        for index,result in enumerate(executor.map(evaluate_job,jobs,chunksize=1)):
            stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush()
            rows.append({k:v for k,v in result.items() if k!='trace'})
            if (index+1)%10==0:print(f'Evaluated {index+1}/{len(jobs)} paired runs',flush=True)
    summary={suite:{f'{method}_{"filtered" if shield else "raw"}':summarize([r for r in rows if (r['suite']==suite if suite not in ('existing','all') else r['suite']!='stress' if suite=='existing' else True) and r['method']==method and r['shield']==shield])
                  for method in paths for shield in (False,True)} for suite in ['all','existing',*sorted({c['suite'] for c in cases})]}
    report=dict(protocol='Identical frozen configurations and scenario-specific deadlines, each final policy raw and filtered. Reactive traffic responds to each policy. V5 trained with filter; removing it is an ablation. Legacy time observations retain 300s scaling. Training budgets/architectures differ. Rule checks are shared command/forecast diagnostics, not independent legal certification. Previously inspected cases are regressions, not a fresh holdout. No outcome-based checkpoint selection.',
                case_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.cases},
                source_sha256=fingerprint,checkpoint_sha256=checkpoint_hashes,summary=summary,runs=rows)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:summary[k] for k in ('existing','stress')},indent=2),flush=True)
if __name__=='__main__':main()
