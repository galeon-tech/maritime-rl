"""Frozen, paired V1/V2 evaluation; no checkpoint selection on these cases."""
import hashlib,json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from .env import generated_case
from .evaluate import PPOPlanner,summarize
from .train import fingerprint
from ..benchmark import run,scenarios,scenario_config


def main():
 torch.set_num_threads(1)
 root=Path('results/rl');destination=root/'version-comparison';destination.mkdir(exist_ok=True)
 cases=[dict(id=name,suite='canonical',name=name,config=scenario_config(name)) for name in scenarios()]
 for version,count in [('v1',20),('v2',40)]:
  for seed in range(1000000,1000000+count):
   name,cfg=generated_case(seed,version)
   cases.append(dict(id=f'eval-{version}-{seed}',suite=version,name=name,seed=seed,config=cfg))
 manifest=destination/'cases.json'
 if manifest.exists():
  if json.loads(manifest.read_text())!=cases:raise ValueError('Frozen evaluation cases changed')
 else:manifest.write_text(json.dumps(cases,indent=2)+'\n')
 paths={'v1':root/'first-ppo/policy.zip','v2':root/'expanded-ppo/policy.zip'}
 policies={k:PPO.load(p,device='cpu') for k,p in paths.items()}
 rows=[];traces=[]
 for i,case in enumerate(cases):
  for method in ['sampling','v1','v2']:
   result=run(case['name'],mode='sampling' if method=='sampling' else 'ppo',config=case['config'],policy=None if method=='sampling' else PPOPlanner(policies[method]))
   result.update(case_id=case['id'],suite=case['suite'],method=method)
   rows.append({k:v for k,v in result.items() if k!='trace'});traces.append(result)
  print(f"Evaluated {i+1}/{len(cases)}: {case['id']}",flush=True)
 summary={suite:{method:summarize([r for r in rows if r['suite']==suite and r['method']==method]) for method in ['sampling','v1','v2']} for suite in ['canonical','v1','v2']}
 report=dict(protocol='Paired deterministic evaluation. Same 200704-step budget, seed 42 and hyperparameters; final checkpoints, no evaluation-based selection. 13 known canonical cases, 20 legacy unseen seeds, 40 expanded unseen seeds. One training seed only.',fingerprint=fingerprint(),case_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),checkpoint_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},summary=summary,runs=rows)
 (destination/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 (destination/'traces.json').write_text(json.dumps(traces,allow_nan=False)+'\n')
 print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
