"""Frozen paired V1-V4 regressions and a new pre-training frozen stress suite."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
import torch
from stable_baselines3 import PPO
from .generator_v4 import case
from .evaluate import PPOPlanner,summarize
from .train import fingerprint
from ..benchmark import run

ROOT=Path('results/rl')
OUT=ROOT/'v4-comparison'
PATHS={'v1':ROOT/'first-ppo/policy.zip','v2':ROOT/'expanded-ppo/policy.zip','v3':ROOT/'curriculum-ppo/policy.zip',
       'v4_matched':ROOT/'sustained-ppo/checkpoint-200704.zip','v4':ROOT/'sustained-ppo/policy.zip'}

def freeze():
 OUT.mkdir(exist_ok=True)
 path=OUT/'stress-cases.json'
 if path.exists():return json.loads(path.read_text())
 rows=[]
 for group in ('sustained','dense','maneuvering','reactive'):
  seed=2_000_000+len(rows)*1000
  while len([r for r in rows if r['group']==group])<10:
   name,cfg=case(seed,stress=group!='sustained');seed+=1
   b=cfg['traffic_behaviors']
   if group=='maneuvering' and b.count('scripted')<3:continue
   if group=='reactive' and b.count('cooperative')+b.count('delayed')<3:continue
   rows.append(dict(id=f'stress-{group}-{len(rows):02}',suite='stress',group=group,seed=seed-1,name=name,config=cfg))
 path.write_text(json.dumps(rows,indent=2)+'\n')
 return rows

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true');parser.add_argument('--baselines-only',action='store_true');parser.add_argument('--matched-only',action='store_true');args=parser.parse_args()
 stress=freeze()
 if args.freeze_only:
  print('Frozen',len(stress),'stress cases:',hashlib.sha256((OUT/'stress-cases.json').read_bytes()).hexdigest());return
 torch.set_num_threads(1)
 old=ROOT/'version-comparison/cases.json'
 baseline=json.loads((ROOT/'v3-comparison/report.json').read_text())
 assert hashlib.sha256(old.read_bytes()).hexdigest()==baseline['case_sha256']
 for k in ('v1','v2','v3'):
  assert hashlib.sha256(PATHS[k].read_bytes()).hexdigest()==baseline['checkpoint_sha256'][k]
 cases=json.loads(old.read_text())+stress
 selected={k:p for k,p in PATHS.items() if (not args.baselines_only or k in ('v1','v2','v3')) and (not args.matched_only or k!='v4')}
 models={k:PPO.load(p,device='cpu') for k,p in selected.items()}
 cache=OUT/'cache';cache.mkdir(exist_ok=True)
 hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in selected.items()}
 rows=[]
 # Persist each case as it completes. No best-checkpoint selection or tuning.
 with (OUT/('baseline-traces.jsonl' if args.baselines_only else 'matched-traces.jsonl' if args.matched_only else 'traces.jsonl')).open('w') as traces:
  for n,c in enumerate(cases):
   for method in ['sampling',*models]:
    identity=hashlib.sha256(json.dumps(dict(case=c,method=method,checkpoint=hashes.get(method),fingerprint=fingerprint()),sort_keys=True).encode()).hexdigest()
    saved=cache/f'{identity}.json'
    r=json.loads(saved.read_text()) if saved.exists() else run(c['name'],mode='sampling' if method=='sampling' else 'ppo',config=c['config'],policy=None if method=='sampling' else PPOPlanner(models[method]),navigation_monitor=True)
    r.update(case_id=c['id'],suite=c['suite'],method=method,group=c.get('group'))
    saved.write_text(json.dumps(r,allow_nan=False))
    traces.write(json.dumps(r,allow_nan=False)+'\n');traces.flush()
    rows.append({k:v for k,v in r.items() if k!='trace'})
   print(f'Evaluated {n+1}/{len(cases)}: '+json.dumps({r['method']:('collision' if r['collision'] else 'arrived' if r['reached'] else 'timeout') for r in rows[-(len(models)+1):]}),flush=True)
 if args.baselines_only or args.matched_only:return
 summary={suite:{m:summarize([r for r in rows if r['suite']==suite and r['method']==m]) for m in ['sampling',*models]} for suite in ('canonical','v1','v2','stress')}
 for suite,methods in summary.items():
  for method,metrics in methods.items():
   chosen=[r for r in rows if r['suite']==suite and r['method']==method]
   metrics['navigation_proxy_flagged_runs']=sum(bool(r['navigation_rule_counts']) for r in chosen)
   counts=Counter()
   for r in chosen:counts.update(r['navigation_rule_counts'])
   metrics['navigation_proxy_decision_counts']=dict(counts)
 report=dict(protocol='Same configs, dynamics, observations and 300s horizon; reactive targets respond to each policy, so their trajectories can differ. Seed 42. V1/V2/V4-matched: 200704 steps; V3/V4-final: 602112. Existing cases are development regressions. Stress suite frozen before V4 training, no outcome-based selection. Safe completion means arrival without a 20m margin breach, not COLREG compliance. All baselines rerun. Numerical rule monitors are reward-aligned diagnostics, not independent legal validation. Dynamic solvability is not guaranteed.',
   fingerprint=fingerprint(),case_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),stress_sha256=hashlib.sha256((OUT/'stress-cases.json').read_bytes()).hexdigest(),checkpoint_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in PATHS.items()},summary=summary,runs=rows)
 (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
