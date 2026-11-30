"""Deterministic scenario budgets, computed before any policy acts."""
from math import ceil,hypot,isfinite
from ..core import Vessel
from ..routing import route_to


def mission_budget(config, margin=20., reference_speed=3.):
    if not isfinite(reference_speed) or reference_speed<=0:raise ValueError('Positive reference speed required')
    own,goal=Vessel(**config['own']),Vessel(**config['goal'])
    distance=route_to(own,goal,config.get('polygons',[]),margin)[1]
    if not isfinite(distance):raise ValueError('No static route at the configured clearance')
    contacts=[Vessel(**v) for v in [config['target'],*config.get('extras',[])]]
    active=sum(hypot(v.x-own.x,v.y-own.y)<1000 for v in contacts)
    allowance=min(180,20*active)
    seconds=2*ceil(max(120,1.8*distance/reference_speed+30+allowance)/2)
    return dict(seconds=seconds,route_length_m=distance,reference_speed_m_s=reference_speed,
                route_factor=1.8,startup_allowance_s=30,traffic_allowance_s=allowance,
                scope='Fixed before rollout; static-route estimate plus conservative traffic allowance, not a feasibility guarantee')
