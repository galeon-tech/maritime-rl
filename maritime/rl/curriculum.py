"""Fixed training schedule, independent of evaluation performance."""
from random import Random
from dataclasses import asdict
from ..core import Vessel
from .env import legacy_case
from .generator import expanded_case

# Absolute vector-step boundaries permit matched-budget comparisons.
STAGES=[(0,'goal'),(32768,'single_contact'),(81920,'static_layout'),(131072,'mixed_traffic'),(196608,'full_distribution')]

def stage_at(steps):return max(i for i,(start,_) in enumerate(STAGES) if steps>=start)

def case(seed,stage):
    rng=Random(seed)
    if stage==4:return expanded_case(seed)
    if stage==0:
        cfg=dict(own=asdict(Vessel(0,0,rng.uniform(-.5,.5),rng.uniform(.5,3))),goal=asdict(Vessel(rng.uniform(-60,60),rng.uniform(120,350),0,0)),target=asdict(Vessel(1800,1800,0,0)),extras=[],polygons=[],maneuvers=[])
        return 'clear',cfg
    if stage==1:
        # Rejection sampling preserves the original distribution's geometry.
        for offset in range(100):
            name,cfg=legacy_case((seed+offset)%1000000)
            if name in ('clear','head_on','crossing_give_way','crossing_stand_on','overtaking'):return name,cfg
        raise RuntimeError('No single-contact curriculum case')
    name,cfg=expanded_case(seed)
    if stage==2:
        cfg['target']=asdict(Vessel(1800,1800,0,0));cfg['extras']=[];cfg['maneuvers']=[]
    else:
        cfg['extras']=cfg['extras'][:1];cfg['maneuvers']=[]
    return name,cfg
