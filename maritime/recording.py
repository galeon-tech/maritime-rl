"""Local, self-contained run artifacts without machine paths or author metadata."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from .core import Model


def engine_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('core.py','routing.py','planner.py','benchmark.py','traffic.py','navigation_rules.py'):
        digest.update(name.encode())
        digest.update((root/name).read_bytes())
    return digest.hexdigest()


def save_run(result, directory):
    payload = dict(result, schema_version=1, engine_sha256=engine_fingerprint())
    # Runtime is useful evidence but is deliberately excluded from identity.
    identity = {k:v for k,v in payload.items() if k != 'runtime_p95_ms'}
    run_id = hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest()[:24]
    payload['run_id'] = run_id
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile('w',dir=directory,suffix='.tmp',delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload,stream,allow_nan=False)
            stream.write('\n')
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(directory/f'{run_id}.json')
    return payload


def rerun(artifact):
    from .benchmark import run, add_projections
    inputs = dict(artifact['replay_input'])
    if inputs['mode'] not in ('sampling','cpa','waypoint'):
        raise ValueError('Learned runs require their checkpoint; use maritime.rl.evaluate')
    protocol=inputs.pop('evaluation_protocol','legacy')
    shield=inputs.pop('shield',True)
    inputs['model'] = Model(**inputs['model'])
    audited=None
    if protocol=='v5':
        from .v5.adapter import AuditedPlanner,annotate
        from .planner import Planner
        audited=AuditedPlanner(Planner(margin=inputs['margin'],mode=inputs['mode'],model=inputs['model'],cruise_speed=inputs['cruise_speed'],horizon=inputs['horizon']),inputs['model'],inputs['margin'],shield)
        inputs['policy']=audited
    result = run(**inputs)
    if audited:annotate(result,audited,artifact['mission_budget'])
    if artifact.get('trace') and 'projection' in artifact['trace'][0]:
        add_projections(result)
    result['replayed_from'] = artifact.get('run_id')
    result['same_engine'] = artifact.get('engine_sha256') == engine_fingerprint()
    return result
