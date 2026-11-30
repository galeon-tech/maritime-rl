"""Local UI/API server. Run: python3 -m maritime.server (after web build)."""
import argparse
import json
import math
import re
import importlib.util
import hashlib
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
from .benchmark import run, scenarios, scenario_config, add_projections
from .recording import save_run
from .core import Model, Vessel, step

MODEL_BOUNDS = dict(max_speed=(.5,12), acceleration=(.02,2), deceleration=(.02,2),
                    max_steering=(.05,1), steering_rate=(.01,.5), yaw_gain=(.005,.2), yaw_time=(1,10))


def number(value, low, high):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
        raise ValueError(f'Expected a finite number between {low} and {high}')
    return value


def templates():
    result={name:scenario_config(name) for name in scenarios()}
    path=Path(__file__).resolve().parent.parent/'results/rl/version-comparison/cases.json'
    if path.exists():
        result.update({c['id']:c['config'] for c in json.loads(path.read_text()) if c['id'].startswith('eval-')})
    stress=Path(__file__).resolve().parent.parent/'results/rl/v4-comparison/stress-cases.json'
    if stress.exists():result.update({c['id']:c['config'] for c in json.loads(stress.read_text())})
    result.update(demo_templates())
    return result


from functools import lru_cache
@lru_cache(maxsize=1)
def demo_templates():
    from .rl.generator_v4 import case
    return {f'demo-v4-{i:02}':case(3_000_000+i)[1] for i in range(8)}


def simulate(body):
    if not isinstance(body,dict): raise ValueError('Expected an object')
    name=body.get('scenario')
    if name not in templates(): raise ValueError('Unknown scenario')
    mode=body.get('planner','sampling')
    if mode not in ('sampling','cpa','waypoint','ppo'): raise ValueError('Unknown planner')
    original=templates()[name]
    config=json.loads(json.dumps(original))
    overrides=body.get('vessels',{})
    if not isinstance(overrides,dict) or set(overrides)-{'own','target','goal'}: raise ValueError('Unknown vessel')
    for who,fields in overrides.items():
        if not isinstance(fields,dict) or set(fields)-{'x','y','heading','speed','radius'}: raise ValueError('Unknown vessel parameter')
        for key,value in fields.items():
            bounds={'x':(-2000,2000),'y':(-2000,2000),'heading':(-math.pi*2,math.pi*2),'speed':(0,12),'radius':(.5,30)}[key]
            config[who][key]=number(value,*bounds)
    if 'extras' in body:
        supplied_extras=body['extras']
        if not isinstance(supplied_extras,list) or len(supplied_extras)>7:
            raise ValueError('Expected at most seven additional contacts')
        config['extras']=[]
        for fields in supplied_extras:
            if not isinstance(fields,dict) or set(fields)-{'x','y','heading','speed','radius'}:
                raise ValueError('Unknown contact parameter')
            state=asdict(Vessel(0,0,0))
            for key,value in fields.items():
                bounds={'x':(-2000,2000),'y':(-2000,2000),'heading':(-math.pi*2,math.pi*2),'speed':(0,12),'radius':(.5,30)}[key]
                state[key]=number(value,*bounds)
            config['extras'].append(state)
    settings=asdict(Model())
    supplied=body.get('model',{})
    if not isinstance(supplied,dict) or set(supplied)-set(MODEL_BOUNDS): raise ValueError('Unknown model parameter')
    for key,value in supplied.items(): settings[key]=number(value,*MODEL_BOUNDS[key])
    model=Model(**settings)
    cruise=number(body.get('cruise_speed',3),.1,model.max_speed)
    if config['own']['speed']>model.max_speed: raise ValueError('Initial own speed exceeds maximum speed')
    margin=number(body.get('margin',20),0,100)
    policy=None
    if mode=='ppo':
        if model!=Model() or cruise!=3 or margin!=20:
            raise ValueError('PPO requires the trained motion defaults, 3 m/s cruise and 20 m margin. Restore defaults to compare.')
        try:
            from .rl.catalog import load_policy
            from .rl.evaluate import PPOPlanner
            loaded=load_policy(body.get('checkpoint','original'))
            policy=PPOPlanner(loaded)
        except ImportError as error:
            raise ValueError('Start the server using .venv/bin/python to enable PPO') from error
    protocol=body.get('protocol','legacy')
    if protocol not in ('legacy','v5'):raise ValueError('Unknown evaluation protocol')
    if mode=='ppo' and body.get('checkpoint','').startswith(('v5-','v6-','v7')):
        if protocol!='v5':raise ValueError(f"{body['checkpoint'].split('-')[0].upper()} checkpoints require the scenario-specific V5 evaluation protocol")
        shield=body.get('shield',True)
        if not isinstance(shield,bool):raise ValueError('Safety filter must be a boolean')
        if body['checkpoint'].startswith('v7'):
            from .v7.replay import rollout
        elif body['checkpoint'].startswith('v6-'):
            from .v6.evaluate import rollout
        else:
            from .v5.evaluate import rollout
        result=rollout(loaded,config,shield,name)
        result['checkpoint']=body['checkpoint']
        return add_projections(result)
    limit=300;budget=None;audited=None
    if protocol=='v5':
        from .v5.mission import mission_budget
        from .v5.adapter import AuditedPlanner
        from .planner import Planner
        shield=body.get('shield',True)
        if not isinstance(shield,bool):raise ValueError('Safety filter must be a boolean')
        budget=mission_budget(config,margin,min(3.,cruise,model.max_speed))
        limit=budget['seconds']
        audited=AuditedPlanner(policy or Planner(margin=margin,mode=mode,model=model,cruise_speed=cruise),model,margin,shield)
        policy=audited
    result=run(name if name in scenarios() else 'multi_crossing',mode,config=config,model=model,cruise_speed=cruise,margin=margin,policy=policy,limit=limit)
    result['evaluation_protocol']=protocol
    if audited:
        from .v5.adapter import annotate
        annotate(result,audited,budget)
    result['scenario']=name
    if mode=='ppo': result['checkpoint']=body.get('checkpoint','original')
    return add_projections(result)


LOCK=Lock()
class Handler(SimpleHTTPRequestHandler):
    def reply(self,status,data):
        encoded=json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(encoded)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path=='/api/evaluation/v7':
            from .rl.catalog import ROOT,V7_RUNS,directory
            path=getattr(self.server,'v7_evaluation_report',ROOT/'v7-readiness/report.json')
            if not path.exists():return self.reply(200,dict(pending=True))
            report=json.loads(path.read_text())
            for version,(arm,seed) in V7_RUNS.items():
                checkpoint=directory(version)/'policy.zip'
                if not checkpoint.exists() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=report['checkpoint_sha256'][arm][str(seed)]:
                    return self.reply(200,dict(pending=True,reason='Comparison checkpoint mismatch'))
            return self.reply(200,report)
        if self.path=='/api/evaluation/v6':
            path=getattr(self.server,'v6_evaluation_report',Path(__file__).resolve().parent.parent/'results/rl/v6-comparison/report.json')
            if not path.exists():return self.reply(200,dict(pending=True))
            report=json.loads(path.read_text())
            from .rl.catalog import directory
            for version in ('v5','v6'):
                checkpoint=directory(version)/'policy.zip'
                if not checkpoint.exists() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=report['checkpoint_sha256'].get(version):
                    return self.reply(200,dict(pending=True,reason='Comparison checkpoint mismatch'))
            return self.reply(200,{k:report[k] for k in ('protocol','summary','checkpoint_sha256','case_sha256')})
        if self.path=='/api/evaluation/v5':
            path=getattr(self.server,'evaluation_report',Path(__file__).resolve().parent.parent/'results/rl/v5-comparison/report.json')
            if not path.exists():return self.reply(200,dict(pending=True))
            report=json.loads(path.read_text())
            from .rl.catalog import directory
            checkpoint=directory('v5')/'policy.zip'
            if not checkpoint.exists() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=report['checkpoint_sha256'].get('v5'):
                return self.reply(200,dict(pending=True,reason='No matching evaluation report for the selected V5 run'))
            return self.reply(200,{k:report[k] for k in ('protocol','summary','checkpoint_sha256','case_sha256')})
        if self.path=='/api/templates':
            from .rl.catalog import public_checkpoints
            policies=public_checkpoints() if importlib.util.find_spec('stable_baselines3') else []
            return self.reply(200,dict(scenarios=templates(),model=asdict(Model()),checkpoints=policies))
        if self.path in ('/api/training','/api/training/v1','/api/training/v2','/api/training/v3','/api/training/v4','/api/training/v5','/api/training/v6','/api/training/v7','/api/training/v7s43','/api/training/v7s44','/api/training/v7f42','/api/training/v7f43','/api/training/v7f44'):
            from .rl.catalog import history
            return self.reply(200,history(self.path.rsplit('/',1)[-1] if self.path.rsplit('/',1)[-1] in ('v1','v2','v3','v4','v5','v6','v7','v7s43','v7s44','v7f42','v7f43','v7f44') else 'v1'))
        episode=re.fullmatch(r'/api/training/episodes/([0-9]+)(?:/(v1|v2|v3|v4|v5|v6|v7|v7s43|v7s44|v7f42|v7f43|v7f44))?',self.path)
        if episode:
            from .rl.catalog import sample
            try:return self.reply(200,add_projections(sample(int(episode[1]),episode[2] or 'v1')))
            except ValueError as error:return self.reply(404,{'error':str(error)})
        match=re.fullmatch(r'/api/runs/([0-9a-f]{24})\.json',self.path)
        if match:
            path=self.server.runs_directory/f'{match[1]}.json'
            if path.is_file():
                return self.reply(200,json.loads(path.read_text()))
            return self.reply(404,{'error':'Run not found'})
        if self.path.startswith('/api/'): return self.reply(404,{'error':'Unknown endpoint'})
        return super().do_GET()

    def do_POST(self):
        if self.path not in ('/api/run','/api/compare'): return self.reply(404,{'error':'Unknown endpoint'})
        origin=self.headers.get('Origin')
        if origin and origin not in (f'http://{self.headers.get("Host")}', 'http://127.0.0.1:5173','http://localhost:5173'):
            return self.reply(403,{'error':'Origin not allowed'})
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':
            return self.reply(415,{'error':'Use application/json'})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16384: raise ValueError('Invalid request size')
            body=json.loads(self.rfile.read(length))
        except (ValueError,UnicodeDecodeError): return self.reply(400,{'error':'Invalid JSON request'})
        if not LOCK.acquire(blocking=False): return self.reply(429,{'error':'A simulation is already running'})
        try:
            if self.path=='/api/compare':
                if not isinstance(body,dict):raise ValueError('Expected an object')
                if body.get('compare_versions'):
                    from .rl.catalog import checkpoints
                    records=checkpoints()
                    ids=['original']+[max((v['steps'],k) for k,v in records.items() if v.get('version')==version)[1] for version in ('v2','v3','v4','v5','v6','v7','v7f42') if any(v.get('version')==version for v in records.values()) and (version not in ('v5','v6','v7','v7s43','v7s44','v7f42','v7f43','v7f44') or body.get('protocol')=='v5')]
                    results=[simulate(dict(body,planner='sampling'))]+[simulate(dict(body,planner='ppo',checkpoint=identifier)) for identifier in ids]
                else:results=[simulate(dict(body,planner=method)) for method in ('sampling','ppo')]
                return self.reply(200,dict(runs=[save_run(r,self.server.runs_directory) for r in results]))
            self.reply(200,save_run(simulate(body),self.server.runs_directory))
        except (ValueError,TypeError,KeyError) as error:
            self.reply(400,{'error':str(error)})
        except OSError:
            self.reply(500,{'error':'Could not save run artifact; check the server runs directory'})
        finally: LOCK.release()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=4324)
    parser.add_argument('--runs-dir',type=Path,default=Path(__file__).resolve().parent.parent/'results'/'runs')
    parser.add_argument('--v5-run',type=Path,help='Completed local V5 training directory')
    parser.add_argument('--comparison',type=Path,default=Path(__file__).resolve().parent.parent/'results/rl/v5-comparison/report.json')
    parser.add_argument('--v6-run',type=Path,help='Completed local V6 training directory')
    parser.add_argument('--comparison-v6',type=Path,default=Path(__file__).resolve().parent.parent/'results/rl/v6-comparison/report.json')
    parser.add_argument('--v7-root',type=Path,help='Completed six-run V7 experiment directory')
    args=parser.parse_args()
    if args.v7_root:
        from .rl.catalog import configure_v7
        try:configure_v7(args.v7_root)
        except (ValueError,OSError) as error:parser.error(str(error))
    if args.v5_run:
        from .rl.catalog import configure_v5
        try:configure_v5(args.v5_run)
        except (OSError,ValueError) as error:parser.error(str(error))
    if args.v6_run:
        from .rl.catalog import configure_v6
        try:configure_v6(args.v6_run)
        except (OSError,ValueError) as error:parser.error(str(error))
    root=Path(__file__).resolve().parent.parent/'web'/'dist'
    if not root.is_dir(): parser.error('Build the UI first: cd web && npm install && npm run build')
    server=ThreadingHTTPServer(('127.0.0.1',args.port),lambda *a,**kw:Handler(*a,directory=str(root),**kw))
    server.runs_directory=args.runs_dir
    server.evaluation_report=args.comparison
    server.v6_evaluation_report=args.comparison_v6
    if args.v7_root:server.v7_evaluation_report=args.v7_root/"report.json"
    print(f'Maritime RL Lab: http://127.0.0.1:{args.port}',flush=True)
    server.serve_forever()


if __name__=='__main__': main()
