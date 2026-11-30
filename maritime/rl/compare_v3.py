"""Evaluate V3 at matched and extended budgets on the immutable V1/V2 cases."""
import json,hashlib
from pathlib import Path
import torch
from stable_baselines3 import PPO
from .evaluate import PPOPlanner,summarize
from .train import fingerprint
from ..benchmark import run

def main():
 torch.set_num_threads(1)
 root=Path('results/rl');out=root/'v3-comparison';out.mkdir(exist_ok=True)
 source=root/'version-comparison';manifest=source/'cases.json';cases=json.loads(manifest.read_text())
 baseline=json.loads((source/'report.json').read_text())
 assert hashlib.sha256(manifest.read_bytes()).hexdigest()==baseline['case_sha256']
 oldpaths={'v1':root/'first-ppo/policy.zip','v2':root/'expanded-ppo/policy.zip'}
 for version,p in oldpaths.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==baseline['checkpoint_sha256'][version]
 # Recheck old PPO trajectories against stored outputs before reusing their
 # paired baseline rows; physics, actions, observations and horizon are unchanged.
 for version,path in oldpaths.items():
  model=PPO.load(path,device='cpu')
  for case in (cases[0],cases[-1]):
   r=run(case['name'],mode='ppo',config=case['config'],policy=PPOPlanner(model))
   old=next(x for x in baseline['runs'] if x['case_id']==case['id'] and x['method']==version)
   for key in ('reached','collision','minimum_clearance_m','elapsed_s'):assert r[key]==old[key],key
 paths={'v3_matched':root/'curriculum-ppo/checkpoint-200704.zip','v3':root/'curriculum-ppo/policy.zip'}
 models={k:PPO.load(p,device='cpu') for k,p in paths.items()}
 rows=list(baseline['runs']);traces=[]
 for i,case in enumerate(cases):
  for method,model in models.items():
   r=run(case['name'],mode='ppo',config=case['config'],policy=PPOPlanner(model))
   r.update(case_id=case['id'],suite=case['suite'],method=method)
   rows.append({k:v for k,v in r.items() if k!='trace'});traces.append(r)
  print(f'Evaluated V3 on {i+1}/{len(cases)} cases',flush=True)
 methods=['sampling','v1','v2','v3_matched','v3']
 summary={suite:{method:summarize([r for r in rows if r['suite']==suite and r['method']==method]) for method in methods} for suite in ('canonical','v1','v2')}
 report=dict(protocol='Same frozen cases, 300s horizon and observations. V1/V2 and V3-matched: 200704 steps; final V3: 602112 steps. V3 changes rewards and curriculum together, not a causal ablation. One seed (42); final checkpoints selected by budget, not results. Baseline rows reused with original-model and manifest hashes verified and old PPO spot checks. These cases are now development regressions, not a fresh blind test.',fingerprint=fingerprint(),case_sha256=baseline['case_sha256'],baseline_report_sha256=hashlib.sha256((source/'report.json').read_bytes()).hexdigest(),checkpoint_sha256={**baseline['checkpoint_sha256'],**{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}},summary=summary,runs=rows)
 (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 (out/'traces.json').write_text(json.dumps(traces,allow_nan=False)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
