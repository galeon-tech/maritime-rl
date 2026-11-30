"""Deterministic bounded reactive traffic. No access to ownship future actions.

These agents are deliberately simple, not certified COLREG controllers. Delayed
agents wait for a smaller CPA horizon; non-cooperative agents follow scripts.
"""
from dataclasses import replace
from math import radians
from .core import cpa, wrap, clip
from .planner import classify


def react(contacts, own, behaviors, dt=1.):
    result=[]
    for i,v in enumerate(contacts):
        behavior=behaviors[i] if i<len(behaviors) else 'scripted'
        t,d=cpa(v,own)
        horizon=90 if behavior=='cooperative' else 35
        active=(behavior in ('cooperative','delayed') and t<horizon
                and d-v.radius-own.radius<35
                and classify(v,own) in ('head_on','give_way','overtaking'))
        if active:
            # Smooth starboard turn and slowing; no instant heading or speed jump.
            v=replace(v,heading=wrap(v.heading+radians(1.5)*dt),speed=max(.4,v.speed-.08*dt))
        result.append(v)
    return result
