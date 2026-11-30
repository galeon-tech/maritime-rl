"""Numerical-state navigation environment sharing the benchmark physics kernel."""
import copy
from dataclasses import asdict, replace
from math import sin, cos, hypot, pi
from random import Random
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from ..core import Vessel, Model, bearing, wrap, cpa, advance_scene, apply_maneuvers
from ..planner import classify
from ..benchmark import scenario_config

MAX_CONTACTS=8
MAX_POLYGONS=2
GAMMA=.995
OBS_SIZE=10+MAX_CONTACTS*10+MAX_POLYGONS*9


def generated_case(seed,version='v1'):
    if version=='v4':
        from .generator_v4 import case
        return case(seed)
    if version=='v2':
        from .generator import expanded_case
        return expanded_case(seed)
    if version!='v1':raise ValueError('Unknown generator version')
    return legacy_case(seed)


def legacy_case(seed):
    """Training seeds [0,1e6); evaluation seeds >=1e6, same distribution."""
    rng=Random(seed)
    name=rng.choices(['clear','head_on','crossing_give_way','crossing_stand_on','overtaking',
                     'static_obstacle','exclusion','multi_crossing','multi_head_on'],
                    weights=[20,15,15,10,5,10,5,10,10])[0]
    cfg=scenario_config(name)
    angle,scale=rng.uniform(-pi,pi),rng.uniform(.65,1.15)
    def xy(x,y): return scale*(x*cos(angle)+y*sin(angle)),scale*(-x*sin(angle)+y*cos(angle))
    for v in [cfg['own'],cfg['target'],cfg['goal'],*cfg['extras']]:
        v['x'],v['y']=xy(v['x'],v['y'])
        v['heading']=wrap(v['heading']+angle)
    cfg['own']['speed']=rng.uniform(1.5,3.5)
    for v in [cfg['target'],*cfg['extras']]:
        if v['speed']>0: v['speed']*=rng.uniform(.8,1.2)
    cfg['polygons']=[[list(xy(x,y)) for x,y in poly] for poly in cfg['polygons']]
    return name,cfg


def observe(own, contacts, goal, polygons, previous, elapsed, limit=300):
    if len(contacts)>MAX_CONTACTS or len(polygons)>MAX_POLYGONS or any(len(p)!=4 for p in polygons):
        raise ValueError('RL observation supports up to 8 contacts and 2 quadrilateral polygons')
    h=own.heading
    def local(x,y,scale): return ((x*cos(h)-y*sin(h))/scale,(x*sin(h)+y*cos(h))/scale)
    relative=wrap(bearing(own,goal)-h)
    values=[own.speed/4,own.yaw_rate/.3,own.steering/.55,sin(relative),cos(relative),
            hypot(goal.x-own.x,goal.y-own.y)/600,*previous,elapsed/limit,own.radius/30]
    for i in range(MAX_CONTACTS):
        if i>=len(contacts): values.extend([0.]*10);continue
        v=contacts[i];vx,vy=v.velocity;ox,oy=own.velocity;t,d=cpa(own,v)
        values.extend([*local(v.x-own.x,v.y-own.y,600),*local(vx-ox,vy-oy,8),
                       sin(v.heading-h),cos(v.heading-h),v.radius/30,min(t,300)/300,
                       (d-own.radius-v.radius)/600,1])
    for i in range(MAX_POLYGONS):
        if i>=len(polygons): values.extend([0.]*9);continue
        for x,y in polygons[i]: values.extend(local(x-own.x,y-own.y,600))
        values.append(1)
    return np.clip(np.asarray(values,dtype=np.float32),-10,10)


def command(action,own,goal,cruise=3.):
    action=np.asarray(action,dtype=np.float32)
    if action.shape!=(2,) or not np.isfinite(action).all(): raise ValueError('Expected two finite actions')
    a=np.clip(action,-1,1)
    return wrap(bearing(own,goal)+float(a[0])*pi/2),float(a[1]+1)*cruise/2


class NavigationEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self, config=None, model=Model(), margin=20., limit=300, generator='v1',reward_version='legacy',curriculum=False):
        if reward_version not in ('legacy','v3','navigation'):raise ValueError('Unknown reward version')
        self.reward_version=reward_version;self.curriculum=curriculum;self.curriculum_stage=0
        if generator not in ('v1','v2','v4'):raise ValueError('Unknown generator version')
        self.generator=generator
        super().__init__()
        self.fixed_config=copy.deepcopy(config)
        self.model,self.margin,self.limit=model,margin,limit
        if limit<1: raise ValueError('Positive time limit required')
        self.action_space=spaces.Box(-1,1,(2,),dtype=np.float32)
        self.observation_space=spaces.Box(-10,10,(OBS_SIZE,),dtype=np.float32)
        self.finished=True

    def observation(self):
        return observe(self.own,self.contacts,self.goal,self.polygons,self.previous,self.elapsed,self.limit)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if options and 'config' in options:
            cfg=copy.deepcopy(options['config']);self.case_seed=None
        elif self.fixed_config is not None:
            cfg=copy.deepcopy(self.fixed_config);self.case_seed=None
        else:
            self.case_seed=int(self.np_random.integers(0,1_000_000))
            if self.curriculum:
                if self.generator=='v4':
                    from .generator_v4 import curriculum_case
                    _,cfg=curriculum_case(self.case_seed,self.curriculum_stage)
                else:
                    from .curriculum import case
                    _,cfg=case(self.case_seed,self.curriculum_stage)
            else:_,cfg=generated_case(self.case_seed,self.generator)
        from .rules import RuleProxies
        self.rules=RuleProxies()
        from ..navigation_rules import NavigationRules
        self.navigation_rules=NavigationRules(self.model,self.margin)
        self.config=cfg
        self.own=Vessel(**cfg['own']);self.goal=Vessel(**cfg['goal'])
        self.contacts=[Vessel(**v) for v in [cfg['target'],*cfg.get('extras',[])]]
        self.polygons=cfg.get('polygons',[]);self.maneuvers=cfg.get('maneuvers',[])
        self.contacts=apply_maneuvers(self.contacts,self.maneuvers,0)
        self.previous=np.zeros(2,dtype=np.float32);self.elapsed=0;self.finished=False
        self.minimum=float('inf');self.reached=False;self.collision=False
        return self.observation(),{'case_seed':self.case_seed}

    def step(self,action):
        if self.finished: raise RuntimeError('Call reset before stepping a finished episode')
        course,speed=command(action,self.own,self.goal)
        action=np.clip(np.asarray(action,dtype=np.float32),-1,1)
        old_own=self.own
        before=-hypot(self.goal.x-self.own.x,self.goal.y-self.own.y)/100
        terms=dict(progress=0.,time=0.,clearance=0.,smoothness=-.02*float(np.square(action-self.previous).sum()),
                   rule_proxy=0.,success=0.,collision=0.)
        # Small instantaneous rule proxy; independent canonical trajectory tests
        # remain the evaluator. This does not encode full encounter obligations.
        for v in self.contacts:
            t,d=cpa(self.own,v)
            if v.speed>0 and t<160 and d-self.own.radius-v.radius<self.margin:
                role=classify(self.own,v)
                if role in ('head_on','give_way') and wrap(course-self.own.heading)<-.035:
                    terms['rule_proxy']=-.1
        if self.reward_version in ('v3','navigation'):
            terms['rule_proxy']=0.
            if self.reward_version=='navigation':
                terms.update(self.navigation_rules.assess(self.own,self.contacts,course,speed,self.polygons))
            else:
                terms.update(self.rules.penalties(self.own,self.contacts,course,speed,self.polygons))
            terms['smoothness']*=.25
        transition_trace=[]
        for _ in range(2):
            self.contacts=apply_maneuvers(self.contacts,self.maneuvers,self.elapsed)
            from ..traffic import react
            self.contacts=react(self.contacts,self.own,self.config.get('traffic_behaviors',[]))
            self.own,self.contacts,clearances=advance_scene(self.own,self.contacts,self.polygons,course,speed,self.model)
            nearest=min(clearances.values())
            self.minimum=min(self.minimum,nearest);self.elapsed+=1
            terms['time']-=.03 if self.reward_version in ('v3','navigation') else .01
            terms['clearance']-=(.5 if self.reward_version in ('v3','navigation') else .2)*max(0,(self.margin-nearest)/max(1,self.margin))
            self.collision=nearest<=0
            self.reached=not self.collision and hypot(self.goal.x-self.own.x,self.goal.y-self.own.y)<10
            transition_trace.append(dict(own=asdict(self.own),targets=[asdict(v) for v in self.contacts],clearances_m=clearances))
            if self.collision or self.reached or self.elapsed>=self.limit: break
        terminated=self.collision or self.reached
        truncated=self.elapsed>=self.limit and not terminated
        after=0 if terminated else -hypot(self.goal.x-self.own.x,self.goal.y-self.own.y)/100
        terms['progress']=GAMMA*after-before
        terms['success']=20. if self.reached else 0.
        terms['collision']=-50. if self.collision else 0.
        if self.reward_version in ('v3','navigation'):
            # Actual distance reduction, no discount offset or terminal refund.
            # Use static-route length only where both endpoints have a route.
            from ..routing import route_to
            from math import isfinite
            a=route_to(old_own,self.goal,self.polygons,self.margin)[1]
            b=route_to(self.own,self.goal,self.polygons,self.margin)[1]
            delta=a-b if isfinite(a) and isfinite(b) else hypot(old_own.x-self.goal.x,old_own.y-self.goal.y)-hypot(self.own.x-self.goal.x,self.own.y-self.goal.y)
            # Bound route-switch discontinuities by distance physically traveled.
            traveled=hypot(self.own.x-old_own.x,self.own.y-old_own.y)
            terms['progress']=.1*max(-traveled,min(traveled,delta))
            terms['success']=50. if self.reached else 0.
            terms['collision']=-100. if self.collision else 0.
        self.contacts=apply_maneuvers(self.contacts,self.maneuvers,self.elapsed)
        self.previous=action.copy();self.finished=terminated or truncated
        info=dict(curriculum_difficulty=self.config.get('generator_metadata',{}).get('difficulty'),reward_terms=terms,reached=self.reached,collision=self.collision,
                  minimum_clearance_m=self.minimum,margin_violation=self.minimum<self.margin,elapsed_s=self.elapsed,
                  transition_trace=transition_trace, navigation_rules=copy.deepcopy(self.navigation_rules.last))
        return self.observation(),sum(terms.values()),bool(terminated),bool(truncated),info
