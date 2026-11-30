"""Allowlisted local checkpoints and histories; no client-supplied file paths."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'results'/'rl'


RUNS={'v1':'learning-history','v2':'expanded-ppo','v3':'curriculum-ppo','v4':'sustained-ppo','v5':'aligned-ppo','v6':'unfiltered-ppo'}

V7_RUNS={'v7':('raw',42),'v7s43':('raw',43),'v7s44':('raw',44),'v7f42':('filtered',42),'v7f43':('filtered',43),'v7f44':('filtered',44)}
RUNS.update({v:f'v7-readiness/{arm}/seed-{seed}' for v,(arm,seed) in V7_RUNS.items()})

def version_label(version):
    if version in V7_RUNS:
        arm,seed=V7_RUNS[version]
        return f'V7 · {arm} training · seed {seed}'
    return version.upper()

def directory(version):
    if version not in RUNS:raise ValueError('Unknown training version')
    return ROOT/RUNS[version]


def configure_v5(path):
    """Select a local run at server startup; HTTP clients cannot supply paths."""
    path=Path(path).resolve()
    metadata=json.loads((path/'training.json').read_text())
    if metadata.get('version')!='v5' or not (path/'history.json').is_file() or not (path/'policy.zip').is_file():
        raise ValueError('Select a completed V5 run with training.json and history.json')
    RUNS['v5']=str(path)
    load_policy.cache_clear()

def configure_v6(path):
    """Select a local run at server startup; HTTP clients cannot supply paths."""
    path=Path(path).resolve()
    metadata=json.loads((path/'training.json').read_text())
    if metadata.get('version')!='v6' or not (path/'history.json').is_file() or not (path/'policy.zip').is_file():
        raise ValueError('Select a completed V6 run with training.json and history.json')
    RUNS['v6']=str(path)
    load_policy.cache_clear()

def configure_v7(root):
    root=Path(root).resolve(); selected={}
    for version,(arm,seed) in V7_RUNS.items():
        path=root/arm/f'seed-{seed}'
        metadata=json.loads((path/'training.json').read_text())
        if metadata.get('version')!='v7' or metadata.get('arm')!=arm or metadata.get('seed')!=seed or not (path/'history.json').is_file() or not (path/'policy.zip').is_file():
            raise ValueError('Select a completed six-run V7 experiment')
        selected[version]=str(path)
    RUNS.update(selected);load_policy.cache_clear()


def history(version='v1'):
    path=directory(version)/'history.json'
    result=json.loads(path.read_text()) if path.exists() else dict(checkpoints=[],episodes=[],scope='No recorded training history available')
    transitions=[]
    if version in ('v4','v5','v6') or version in V7_RUNS:
        curriculum=directory(version)/'curriculum.json'
        if curriculum.exists():
            labels=['Clear navigation','One contact','1–3 contacts + obstacles','3–5 contacts + manoeuvres','Full 2–8-contact distribution']
            transitions=[dict(row,label=labels[row['to_stage']]) for row in json.loads(curriculum.read_text())['transitions']]
    elif version=='v3' and result['checkpoints']:
        from .curriculum import STAGES
        transitions=[dict(step=step,from_stage=i-1,to_stage=i,label=name.replace('_',' '),reason='fixed_schedule') for i,(step,name) in enumerate(STAGES) if i]
    result['curriculum_transitions']=transitions
    result['label']=version_label(version)
    return result


def checkpoints():
    result={}
    original=ROOT/'first-ppo'/'policy.zip'
    if original.exists():result['original']=dict(path=original,steps=200704,label='Original PPO · 200,704 steps')
    for version in RUNS:
        for row in history(version)['checkpoints']:
            steps=row['steps'];path=directory(version)/f'checkpoint-{steps}.zip'
            prefix='history' if version=='v1' else version
            if path.exists():result[f'{prefix}-{steps}']=dict(path=path,steps=steps,version=version,label=f'{version_label(version)} · {steps:,} steps')
    return result


def public_checkpoints():
    return [dict(id=k,steps=v['steps'],label=v['label'],version=v.get('version','v1')) for k,v in checkpoints().items()]


@lru_cache(maxsize=3)
def load_policy(identifier):
    import torch
    from stable_baselines3 import PPO
    records=checkpoints()
    if identifier not in records:raise ValueError('Unknown PPO checkpoint')
    torch.set_num_threads(1)
    return PPO.load(records[identifier]['path'],device='cpu')


def sample(index,version='v1'):
    rows=history(version)['episodes']
    row=next((r for r in rows if r['episode']==index and r['sample']),None)
    if row is None:raise ValueError('No recorded trajectory for this episode')
    result=json.loads((directory(version)/'samples'/f'episode-{index}.json').read_text())
    result['training_version']=version
    result['training_start_step']=row['start_step']
    # Older recordings omitted per-frame counters. Their vector batch size is
    # recoverable from the logged start/end counters and two-second decisions.
    decisions=(len(result['trace'])+1)//2
    batch,remainder=divmod(row['steps']-row['start_step'],decisions)
    if remainder:raise ValueError('Training counters do not match recorded decisions')
    for index,frame in enumerate(result['trace']):
        frame.setdefault('training_steps',row['start_step']+(index//2+1)*batch)
    if version in ('v5','v6') or version in V7_RUNS:
        decisions=[frame['safety_decision'] for frame in result['trace'][::2]]
        proposed=Counter();executed=Counter()
        for decision in decisions:
            proposed.update(decision['proposed']['violations']);executed.update(decision['executed']['violations'])
        result['safety_filter']=dict(enabled=all(d['enabled'] for d in decisions),
            interventions=sum(d['intervened'] for d in decisions),infeasible_decisions=sum(d['infeasible'] for d in decisions),
            proposed_violations=dict(proposed),executed_violations=dict(executed))
        result['infeasible_replans']=result['safety_filter']['infeasible_decisions']
    previous=set()
    for frame in result['trace']:
        active={kind for kind,threshold in [('near_miss',30),('margin_breach',20),('collision',0)]
                if frame['clearance_m']<threshold or (kind=='collision' and frame['clearance_m']<=0)}
        for kind in active-previous:
            result['events'].append(dict(time=frame['time'],kind=kind,contact=frame['nearest_contact'],clearance_m=frame['clearance_m']))
        previous=active
    result['near_miss_entries']=sum(e['kind']=='near_miss' for e in result['events'])
    return result
