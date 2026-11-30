import argparse
import json
from pathlib import Path
from .benchmark import run, scenarios, stress_config
from .recording import rerun, save_run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['all',*scenarios()],default='all')
    parser.add_argument('--planner',choices=['sampling','cpa','waypoint','all'],default='sampling')
    parser.add_argument('--output',default='results/benchmark.json')
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--html',help='Write an offline interactive replay HTML file')
    parser.add_argument('--config',help='JSON scenario; canonical checks apply only to an exact supported configuration')
    parser.add_argument('--stress',type=int,default=0,help='Number of synthetic multi-contact cases (not held-out validation)')
    parser.add_argument('--seed',type=int,default=0,help='First stress-case seed')
    parser.add_argument('--replay',help='Rerun a saved JSON artifact with the current engine')
    parser.add_argument('--record-dir',help='Also save individual self-contained run artifacts')
    args=parser.parse_args()
    if not 0 <= args.stress <= 10000: parser.error('--stress must be between 0 and 10000')
    if args.replay and (args.stress or args.config or args.sweep): parser.error('--replay cannot be combined with stress/config/sweep')
    if args.config and args.scenario == 'all':
        parser.error('--config requires a specific --scenario')
    results=[]
    if args.stress and (args.config or args.scenario != 'all'):
        parser.error('--stress cannot be combined with --config or a specific --scenario')
    def cases():
        if args.replay:
            yield rerun(json.loads(Path(args.replay).read_text()))
            return
        for name in (['multi_crossing'] if args.stress else (scenarios() if args.scenario=='all' else [args.scenario])):
            for mode in ['sampling','cpa','waypoint'] if args.planner=='all' else [args.planner]:
                for case in range(args.stress) if args.stress else [None]:
                    config=stress_config(args.seed+case) if case is not None else (json.loads(Path(args.config).read_text()) if args.config else None)
                    for variant in [-.3,0,.3] if args.sweep else [0]:
                        result=run(name,mode,variant=variant,config=config)
                        if case is not None: result['stress_seed']=args.seed+case
                        yield result
    for result in cases():
        if args.record_dir:
            result=save_run(result,args.record_dir)
        if not args.trace and not args.html:
            result.pop('trace')
        results.append(result)
        print(result['scenario'],result['planner'],result.get('stress_seed',result['variant']),
              'collision=',result['collision'],'reached=',result['reached'],
              'margin_breach=',result['margin_violation'],'near_miss_entries=',result['near_miss_entries'],result['rule_checks'],flush=True)
    if args.replay:
        print('Replay engine matches saved run:',results[0]['same_engine'])
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    if args.html:
        from .replay import write_replay
        write_replay(results, args.html)


if __name__=='__main__':
    main()
