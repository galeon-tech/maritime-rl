"""V6 contract: exact holding actions and no overrides by default; V5 safety rewards.

Previous models use maritime.rl.env unchanged. Observation shape and categorical
policy are intentionally incompatible; never load V1–V4 weights into this env.
"""
from dataclasses import asdict
from math import sin,cos,hypot,isfinite,pi
import copy
import numpy as np
from gymnasium import spaces
from ..rl.env import NavigationEnv,observe,OBS_SIZE
from ..core import advance_scene,apply_maneuvers,wrap
from ..traffic import react
from ..routing import route_to
from ..v5.mission import mission_budget
from ..v5.encounters import Encounters,FLAGS
from .control import ACTION_COUNT,command
from ..v5.control import filter_action,prepare

V6_OBS_SIZE=OBS_SIZE+8*11+2+len(FLAGS)

class V6Env(NavigationEnv):
    def __init__(self,config=None,shield=False,max_steps=None,**kwargs):
        if 'limit' in kwargs:raise ValueError('V6 uses scenario budgets; max_steps is an external truncation only')
        super().__init__(config=config,generator='v4',reward_version='navigation',**kwargs)
        if max_steps is not None and (not isinstance(max_steps,int) or max_steps<1):raise ValueError('Positive max_steps required')
        self.shield=shield;self.max_steps=max_steps
        self.action_space=spaces.Discrete(ACTION_COUNT)
        self.observation_space=spaces.Box(-10,10,(V6_OBS_SIZE,),dtype=np.float32)
        self.encounters=None;self.last_intervention=False;self.budget=None;self.previous_flags=set()
    def observation(self):
        base=observe(self.own,self.contacts,self.goal,self.polygons,self.previous,self.elapsed,self.limit)
        extra=self.encounters.features(self.own) if self.encounters is not None else [0.]*88
        return np.clip(np.asarray([*base,*extra,self.limit/900,float(self.last_intervention),*[float(flag in self.previous_flags) for flag in FLAGS]],dtype=np.float32),-10,10)
    def reset(self,*,seed=None,options=None):
        self.encounters=None;self.last_intervention=False;self.previous_flags=set()
        super().reset(seed=seed,options=options)
        self.budget=mission_budget(self.config,self.margin,min(3.,self.model.max_speed))
        self.limit=self.budget['seconds'];self.decisions=0
        self.encounters=Encounters(self.margin);self.encounters.update(self.own,self.contacts,0)
        prepare(self.encounters,self.own,self.contacts,self.polygons,self.model)
        self.previous_flags=set()
        return self.observation(),dict(case_seed=self.case_seed,mission_budget=copy.deepcopy(self.budget))
    def step(self,action):
        if self.finished:raise RuntimeError('Reset a finished episode')
        proposed_course,proposed_speed=command(action,self.own,self.encounters,self.goal)
        self.encounters.update(self.own,self.contacts,self.elapsed)
        prepare(self.encounters,self.own,self.contacts,self.polygons,self.model)
        decision=filter_action(self.encounters,self.own,self.contacts,self.goal,self.polygons,proposed_course,proposed_speed,self.model,self.shield)
        course,speed=decision['executed']['course'],decision['executed']['speed']
        old=self.own;before=route_to(old,self.goal,self.polygons,self.margin)[1]
        frames=[];terms=dict(progress=0.,time=0.,clearance=0.,arrival=0.,collision=0.,deadline=0.,rules=0.,intervention=0.)
        flags=set(decision['proposed']['violations'])
        terms['rules']=-5*len(flags-self.previous_flags)-.2*len(flags)
        terms['intervention']=-1. if decision['intervened'] else 0.
        for _ in range(2):
            self.contacts=apply_maneuvers(self.contacts,self.maneuvers,self.elapsed)
            self.contacts=react(self.contacts,self.own,self.config.get('traffic_behaviors',[]))
            self.own,self.contacts,gaps=advance_scene(self.own,self.contacts,self.polygons,course,speed,self.model)
            nearest=min(gaps.values());self.minimum=min(self.minimum,nearest);self.elapsed+=1
            terms['time']-=.01
            terms['clearance']-=max(0,(self.margin-nearest)/max(1,self.margin))
            self.collision=nearest<=0
            self.reached=not self.collision and hypot(self.own.x-self.goal.x,self.own.y-self.goal.y)<10
            frames.append(dict(own=asdict(self.own),targets=[asdict(v) for v in self.contacts],clearances_m=gaps))
            if self.collision or self.reached or self.elapsed>=self.limit:break
        after=route_to(self.own,self.goal,self.polygons,self.margin)[1]
        traveled=hypot(self.own.x-old.x,self.own.y-old.y)
        if isfinite(before) and isfinite(after):terms['progress']=30*max(-traveled,min(traveled,before-after))/max(1,self.budget['route_length_m'])
        deadline=self.elapsed>=self.limit and not self.reached and not self.collision
        terms['arrival']=50. if self.reached else 0.
        terms['collision']=-500. if self.collision else 0.
        terms['deadline']=-50. if deadline else 0.
        self.decisions+=1
        terminated=self.collision or self.reached or deadline
        truncated=self.max_steps is not None and self.decisions>=self.max_steps and not terminated
        self.finished=terminated or truncated
        self.contacts=apply_maneuvers(self.contacts,self.maneuvers,self.elapsed)
        self.encounters.update(self.own,self.contacts,self.elapsed)
        prepare(self.encounters,self.own,self.contacts,self.polygons,self.model)
        self.previous=np.asarray([wrap(course-old.heading)/pi,2*speed/4-1],dtype=np.float32)
        self.previous_flags=flags;self.last_intervention=decision['intervened']
        info=dict(evaluation_protocol="v5",policy_version="v6",reward_terms=terms,reached=self.reached,collision=self.collision,deadline=deadline,
                  elapsed_s=self.elapsed,minimum_clearance_m=self.minimum,margin_violation=self.minimum<self.margin,
                  termination_reason='collision' if self.collision else 'arrival' if self.reached else 'mission_deadline' if deadline else 'external_limit' if truncated else None,
                  mission_budget=copy.deepcopy(self.budget),decision=copy.deepcopy(decision),transition_trace=frames,
                  curriculum_difficulty=self.config.get('generator_metadata',{}).get('difficulty'))
        return self.observation(),sum(terms.values()),bool(terminated),bool(truncated),info
