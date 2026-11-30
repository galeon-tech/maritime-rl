"""Categorical actions and a model-based action filter, no Gaussian clipping."""
from math import pi,radians
import numpy as np
from ..core import wrap,bearing,Model
from .encounters import forecast,violations

OFFSETS=(-180,-90,-60,-45,-30,-15,0,15,30,45,60,90)
SPEEDS=(0.,.75,1.5,2.25,3.)  # sixth category explicitly holds actual speed
ACTION_SHAPE=(len(OFFSETS),len(SPEEDS)+1)


def command(action,own):
    a=np.asarray(action)
    if a.shape!=(2,) or not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all():raise ValueError('Two integer action categories required')
    h,s=map(int,a)
    if not (0<=h<ACTION_SHAPE[0] and 0<=s<ACTION_SHAPE[1]):raise ValueError('Action category out of range')
    return wrap(own.heading+radians(OFFSETS[h])),own.speed if s==len(SPEEDS) else SPEEDS[s]


def assess(encounters,own,contacts,polygons,course,speed,model=Model()):
    prediction=forecast(own,contacts,polygons,course,speed,model)
    contingency=None
    # A stand-on command need not hold forever. Require a collision-free
    # escape after the two-second action commitment, not indefinite holding.
    duties=list(encounters.states.values())
    holding=bool(duties) and all(e.role in ('stand_on','overtaken') and not e.escalated and abs(wrap(course-e.heading))<=radians(3) and abs(speed-e.speed)<=.2 for e in duties)
    if holding and prediction['minimum']<encounters.margin:
        for offset,escape_speed in ((45,3),(60,1.5),(90,3),(0,0)):
            escape=(wrap(own.heading+radians(offset)),escape_speed)
            alternative=forecast(own,contacts,polygons,course,speed,model,after=escape)
            if alternative['minimum']>=encounters.margin:
                prediction=alternative;contingency=escape;break
    flags=violations(encounters,own,contacts,polygons,course,speed,prediction,model)
    return dict(course=course,speed=speed,prediction=prediction,violations=flags,contingency=contingency)



def prepare(encounters,own,contacts,polygons,model=Model()):
    """Escalate a holding duty when no modeled hold-and-escape option remains.

This is evaluated before observation/action selection, not triggered by a bad
proposal. Escalation latches until the encounter is past and clear.
"""
    for e in encounters.states.values():
        if e.role in ('stand_on','overtaken') and not e.escalated:
            hold=assess(encounters,own,contacts,polygons,e.heading,e.speed,model)
            if hold['prediction']['minimum']<encounters.margin:e.escalated=True


def filter_action(encounters,own,contacts,goal,polygons,course,speed,model=Model(),enabled=True):
    prepare(encounters,own,contacts,polygons,model)
    proposed=assess(encounters,own,contacts,polygons,course,speed,model)
    if not enabled or not proposed['violations']:
        return dict(proposed=proposed,executed=proposed,intervened=False,infeasible=False,enabled=enabled)
    candidates=[(own.heading,0.),(own.heading,own.speed),(bearing(own,goal),3.)]
    for e in encounters.states.values():
        candidates.extend([(e.heading,e.speed),(wrap(e.heading+radians(30)),1.5),(wrap(e.heading+radians(45)),3.)])
    candidates.extend((wrap(own.heading+radians(h)),s) for h in (-90,-45,0,30,60,90,180) for s in (0.,1.5,3.))
    reports=[proposed];seen={(round(course,8),round(speed,8))}
    for ch,sp in candidates:
        key=(round(ch,8),round(sp,8))
        if key in seen:continue
        seen.add(key);reports.append(assess(encounters,own,contacts,polygons,ch,sp,model))
    feasible=[r for r in reports if not r['violations']]
    deviation=lambda r:abs(wrap(r['course']-course))+.4*abs(r['speed']-speed)
    if feasible:
        chosen=min(feasible,key=deviation);infeasible=False
    else:
        # Explicit degraded fallback: maximize predicted clearance. Not a safe
        # certificate; brakes alone can be unsafe against an approaching vessel.
        chosen=max(reports,key=lambda r:(r['prediction']['minimum'],-r['speed']));infeasible=True
    return dict(proposed=proposed,executed=chosen,intervened=True,infeasible=infeasible,enabled=True)
