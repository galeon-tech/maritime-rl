"""Sustained encounters with continuous bearings and bounded multi-leg traffic.

All contacts exist from time zero: no surprise spawning. Encounter times target
nominal ownship progress, not a guarantee of encounter under arbitrary actions.
Start clearance is checked; dynamic solvability is NOT guaranteed.
"""
from dataclasses import asdict
from math import sin,cos,pi
from random import Random
from ..core import Vessel,wrap,advance,apply_maneuvers
from .generator import valid_start


def case(seed, difficulty=4, stress=False):
    rng=Random(seed)
    for attempt in range(300):
        distance=rng.uniform(480,650) if difficulty>=3 else rng.uniform(180,420)
        own=Vessel(0,0,rng.uniform(-.4,.4),rng.uniform(.5,3))
        goal=Vessel(rng.uniform(-80,80),distance,0,0)
        bounds=[(0,0),(1,1),(1,3),(3,5),(2,8)][difficulty]
        count=rng.randint(*( (6,8) if stress else bounds))
        contacts=[];changes=[];behaviors=[];times=[]
        for i in range(count):
            t=(25+(i+.5)/count*210+rng.uniform(-10,10)) if difficulty>=3 else rng.uniform(25,100)
            times.append(t)
            # Continuous angles plus shallow crossing/overtaking/reciprocal families.
            family=rng.choice(['continuous','continuous','shallow','reciprocal','parallel'])
            h=rng.uniform(-pi,pi) if family=='continuous' else rng.choice([-1,1])*rng.uniform(.1,.5) if family=='shallow' else pi+rng.uniform(-.25,.25) if family=='reciprocal' else rng.uniform(-.12,.12)
            speed=rng.uniform(.7,4.8)
            behavior=rng.choice(['hold','scripted','scripted','cooperative','delayed']) if difficulty>=3 else 'hold'
            behaviors.append(behavior)
            script=[]
            if behavior=='scripted':
                current_h,current_speed=h,speed
                for start in (rng.randint(15,40),rng.randint(80,115),rng.randint(150,185),rng.randint(220,250)):
                    duration=rng.randint(18,35)
                    dh=rng.uniform(-1.1,1.1)
                    next_speed=rng.choice([0.,rng.uniform(.7,4.8)])
                    for j in range(1,duration+1):
                        script.append(dict(time=start+j,contact=i,heading=wrap(current_h+dh*j/duration),speed=current_speed+(next_speed-current_speed)*j/duration))
                    current_h=wrap(current_h+dh);current_speed=next_speed
            # Integrate planned path backwards from the intended encounter point.
            # Reactive agents use nominal hold-course path for initial placement.
            v=Vessel(0,0,h,speed,radius=rng.uniform(2,7))
            path=v
            local={c['time']:[dict(c,contact=0)] for c in script}
            for tick in range(int(t)):
                path=apply_maneuvers([path],local.get(tick,[]),tick)[0];path=advance(path,1)
            meet_x=goal.x*min(1,t*3/distance)+rng.uniform(-45,45)
            meet_y=min(distance-25,t*3)+rng.uniform(-25,25)
            contacts.append(Vessel(meet_x-path.x,meet_y-path.y,h,speed,radius=v.radius))
            changes.extend(script)
        if not contacts:contacts=[Vessel(1800,1800,0,0)]
        # Existing obstacle geometry, kept within the unchanged two-polygon input.
        polys=[]
        if difficulty>=2 and rng.random()<.25:
            x=rng.uniform(-45,45);y=rng.uniform(100,distance-50);w=rng.uniform(10,25)
            polys=[[[x-w,y-15],[x+w,y-15],[x+w,y+15],[x-w,y+15]]]
        cfg=dict(own=asdict(own),goal=asdict(goal),target=asdict(contacts[0]),extras=[asdict(v) for v in contacts[1:]],polygons=polys,maneuvers=sorted(changes,key=lambda c:(c['time'],c['contact'])),traffic_behaviors=behaviors)
        if not valid_start(cfg):continue
        angle=rng.uniform(-pi,pi)
        def xy(x,y):return x*cos(angle)+y*sin(angle),-x*sin(angle)+y*cos(angle)
        for v in [cfg['own'],cfg['goal'],cfg['target'],*cfg['extras']]:
            v['x'],v['y']=xy(v['x'],v['y']);v['heading']=wrap(v['heading']+angle)
        cfg['polygons']=[[list(xy(x,y)) for x,y in p] for p in polys]
        for c in cfg['maneuvers']:c['heading']=wrap(c['heading']+angle)
        cfg['generator_metadata']=dict(version='v4',difficulty=difficulty,active_contacts=count,nominal_encounter_times=times,behaviors=behaviors,attempt=attempt,stress=stress)
        return 'multi_crossing',cfg
    raise RuntimeError('Unable to sample separated initial states')


def curriculum_case(seed, stage):
    # Keep 25% earlier-stage cases to reduce forgetting. Log actual difficulty.
    rng=Random(seed)
    level=rng.randrange(stage) if stage>0 and rng.random()<.25 else stage
    return case(seed,level)
