"""Versioned encounter sampling. Scripted traffic, not interactive COLREG agents."""
from dataclasses import asdict
from math import sin, cos, pi, hypot
from random import Random
from ..core import Vessel, wrap, polygon_clearance


def valid_start(cfg):
    vessels=[Vessel(**v) for v in [cfg['own'],cfg['target'],*cfg['extras']]]
    goal=Vessel(**cfg['goal'])
    if any(hypot(a.x-b.x,a.y-b.y)<a.radius+b.radius+40
           for i,a in enumerate(vessels) for b in vessels[i+1:]):return False
    return all(polygon_clearance(v,v,p)>25 for v in [*vessels,goal] for p in cfg['polygons'])


def expanded_case(seed):
    rng=Random(seed)
    for attempt in range(200):
        distance=rng.uniform(350,650)
        own=Vessel(0,0,rng.uniform(-.18,.18),rng.uniform(1.5,3.5))
        goal=Vessel(rng.uniform(-60,60),distance,0,0)
        count=rng.choices([0,1,2,3,4,5,6],[12,25,22,18,12,7,4])[0]
        contacts=[];changes=[];behaviors=[]
        for i in range(count):
            # Independent approach angle and encounter timing, biased toward
            # meaningful encounters rather than mostly distant random traffic.
            h=rng.choice([pi,pi/2,-pi/2,0])+rng.uniform(-.45,.45)
            speed=rng.uniform(.7,4.5)
            t=rng.uniform(35,130)
            meet_y=min(distance-50,3*t)+rng.uniform(-45,45)
            v=Vessel(rng.uniform(-65,65)-speed*sin(h)*t,
                     meet_y-speed*cos(h)*t,h,speed,radius=rng.uniform(2,7))
            contacts.append(v)
            behavior=rng.choices(['hold','yield_turn','turn','slow','stop','accelerate'],[45,15,15,10,5,10])[0]
            behaviors.append(behavior)
            if behavior!='hold':
                start=rng.randint(15,110);duration=rng.randint(12,30)
                dh=rng.uniform(.35,.9) if behavior=='yield_turn' else rng.uniform(-.9,.9) if behavior=='turn' else 0
                end_speed=0 if behavior=='stop' else speed*rng.uniform(.2,.6) if behavior in ('slow','yield_turn') else min(5,speed+rng.uniform(.3,1)) if behavior=='accelerate' else speed
                for tick in range(1,duration+1):
                    changes.append(dict(time=start+tick,contact=i,heading=wrap(h+dh*tick/duration),speed=speed+(end_speed-speed)*tick/duration))
        # The existing engine requires a primary contact; clear scenes use an
        # explicitly remote stationary sentinel, outside the operating area.
        if not contacts:contacts=[Vessel(1800,1800,0,0)]
        layout=rng.choices(['open','obstruction','passage'],[70,20,10])[0]
        polys=[]
        if layout=='obstruction':
            x=rng.uniform(-70,70);y=rng.uniform(130,distance-100)
            w=rng.uniform(15,40);l=rng.uniform(15,40)
            polys=[[[x-w,y-l],[x+w,y-l],[x+w,y+l],[x-w,y+l]]]
        elif layout=='passage':
            half=rng.uniform(45,85);y=rng.uniform(100,160);end=rng.uniform(220,distance-60)
            polys=[[[-180,y],[-half,y],[-half,end],[-180,end]],[[half,y],[180,y],[180,end],[half,end]]]
        cfg=dict(own=asdict(own),target=asdict(contacts[0]),extras=[asdict(v) for v in contacts[1:]],goal=asdict(goal),polygons=polys,maneuvers=sorted(changes,key=lambda c:c['time']))
        if not valid_start(cfg):continue
        # Rotate and translate the whole valid scene without changing geometry.
        angle=rng.uniform(-pi,pi);dx,dy=rng.uniform(-150,150),rng.uniform(-150,150)
        def xy(x,y):return x*cos(angle)+y*sin(angle)+dx,-x*sin(angle)+y*cos(angle)+dy
        for v in [cfg['own'],cfg['goal'],cfg['target'],*cfg['extras']]:
            v['x'],v['y']=xy(v['x'],v['y']);v['heading']=wrap(v['heading']+angle)
        cfg['polygons']=[[list(xy(x,y)) for x,y in p] for p in polys]
        for c in cfg['maneuvers']:c['heading']=wrap(c['heading']+angle)
        cfg['generator_metadata']=dict(version='v2',active_contacts=count,layout=layout,behaviors=behaviors,attempt=attempt)
        return 'multi_crossing',cfg
    raise RuntimeError('Could not generate a valid starting scene')
