"""Bounded COLREG-inspired reward proxies, NOT compliance determinations.

Scope: modeled moving power-driven vessels assumed in sight. Numerical thresholds
are experiment parameters, not legal limits. References: International Rules 8,
13-17, USCG Navigation Rules Handbook (2024 corrected edition), pp. 16,24-26.
No channel/TSS, status, visibility, sensor confidence, lights or signal semantics.
"""
from dataclasses import replace
from math import hypot,sin,cos
from ..core import cpa,bearing,wrap
from ..planner import classify


class RuleProxies:
    def __init__(self):self.encounters={}
    def penalties(self,own,contacts,course,speed,polygons=()):
        terms=dict(rule14_port=0.,rule13_16_keep_clear=0.,rule15_cross_ahead=0.,rule17_hold=0.)
        active=[]
        for i,v in enumerate(contacts):
            dx,dy=v.x-own.x,v.y-own.y
            ovx,ovy=own.velocity;vx,vy=v.velocity
            opening=dx*(vx-ovx)+dy*(vy-ovy)>0
            t,d=cpa(own,v);gap=d-own.radius-v.radius
            risk=not opening and t<120 and gap<40 and v.speed>.2
            if i in self.encounters and opening and hypot(dx,dy)>own.radius+v.radius+60:self.encounters.pop(i)
            if risk and i not in self.encounters:self.encounters[i]=(classify(own,v),own.heading,own.speed)
            if i in self.encounters:active.append((v,t,gap,risk,*self.encounters[i]))
        # Avoid competing preferences in emergencies or mixed-role traffic.
        urgent=any(risk and t<25 and gap<20 for v,t,gap,risk,*_ in active)
        giveway=any(role in ('head_on','give_way','overtaking') for v,t,gap,risk,role,*_ in active)
        candidate=replace(own,heading=course,speed=speed)
        for v,t,gap,risk,role,heading,original_speed in active:
            pt,pd=cpa(candidate,v);predicted_gap=pd-own.radius-v.radius
            if role in ('head_on','give_way','overtaking') and pt<90 and predicted_gap<20:
                terms['rule13_16_keep_clear']=-.05
            if risk and not urgent and not polygons and role=='head_on' and wrap(course-heading)<-.05:
                terms['rule14_port']=-.08
            if risk and role=='give_way' and pt<90 and predicted_gap<40:
                ox,oy=candidate.velocity;vx,vy=v.velocity
                ahead=(own.x+ox*pt-v.x-vx*pt)*sin(v.heading)+(own.y+oy*pt-v.y-vy*pt)*cos(v.heading)
                if ahead>0:terms['rule15_cross_ahead']=-.05
            # Suspend holding preference early; non-yielding traffic must not
            # trap the agent in a duty to hold. No directional reward in polygons.
            if risk and t>60 and role in ('stand_on','overtaken') and not giveway and not polygons and not urgent:
                if abs(wrap(course-heading))>.15 or abs(speed-original_speed)>.4:terms['rule17_hold']=-.02
        return terms
