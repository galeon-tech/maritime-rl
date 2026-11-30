"""Navigation reward/diagnostics for power-driven vessels in sight.

Heuristic proxies for International Rules 6-8 and 13-17, not legal findings.
No sensing confidence, chart semantics, vessel status or restricted visibility.
Distances/times are experiment settings, not COLREG-prescribed thresholds.
V3's reward remains frozen in rl/rules.py.
"""
from math import hypot, radians
from .core import Model, bearing, wrap, cpa, advance_scene
from .planner import classify

def predicted_clearance(own,contacts,course,speed,polygons,model):
    """Same swept linear-segment clearance as advance_scene, vectorized contacts."""
    import numpy as np
    from .core import step, polygon_clearance
    positions=[(own.x,own.y)];state=own;nearest=float("inf")
    for _ in range(90):
        nxt=step(state,course,speed,1,model)
        for polygon in polygons:nearest=min(nearest,polygon_clearance(state,nxt,polygon))
        positions.append((nxt.x,nxt.y));state=nxt
    if contacts:
        times=np.arange(91)[:,None,None]
        targets=np.array([(v.x,v.y) for v in contacts])[None,:,:]+times*np.array([v.velocity for v in contacts])[None,:,:]
        relative=np.asarray(positions)[:,None,:]-targets
        start=relative[:-1];delta=relative[1:]-start
        norm=(delta*delta).sum(axis=2)
        fraction=np.clip(-(start*delta).sum(axis=2)/np.maximum(norm,1e-12),0,1)
        closest=start+fraction[:,:,None]*delta
        gaps=np.sqrt((closest*closest).sum(axis=2))-own.radius-np.array([v.radius for v in contacts])
        nearest=min(nearest,float(gaps.min()))
    return nearest



class NavigationRules:
    def __init__(self, model=Model(), margin=20):
        self.model, self.margin = model, margin
        self.encounters = {}
        self.previous_turn = 0
        self.last = {}

    def assess(self, own, contacts, course, speed, polygons=()):
        # Predict actuator-limited ownship response, not instantaneous turns.
        # Contacts hold their observed velocities; future scripts are unknown.
        predicted = predicted_clearance(own,contacts,course,speed,polygons,self.model)
        risks = []
        for i, v in enumerate(contacts):
            dx, dy = v.x-own.x, v.y-own.y
            vx, vy = v.velocity; ox, oy = own.velocity
            opening = dx*(vx-ox)+dy*(vy-oy)>0
            t, d = cpa(own, v); gap = d-own.radius-v.radius
            risk = not opening and t<120 and gap<2*self.margin
            if i in self.encounters and opening and hypot(dx,dy)>own.radius+v.radius+3*self.margin:
                del self.encounters[i]
            if risk and v.speed>.2 and i not in self.encounters:
                self.encounters[i]=(classify(own,v),own.heading,own.speed)
            if risk:
                risks.append((i,v,t,gap,self.encounters.get(i,('obstacle',own.heading,own.speed))))
        unsafe = predicted < self.margin
        urgent = any(t<25 and gap<self.margin for _,_,t,gap,_ in risks)
        giveway = any(role in ('head_on','give_way','overtaking') for *_,(role,_,_) in risks)
        terms = dict(rule6_speed=0.,rule8_effective_action=0.,rule8_oscillation=0.,
                     rule13_16_keep_clear=0.,rule14_starboard=0.,rule15_cross_ahead=0.,
                     rule17_hold=0.,rule17_emergency_action=0.,rule17c_port=0.)
        if unsafe:
            terms['rule8_effective_action']=-.08
            # Only speeding up into a predicted unsafe trajectory is penalized;
            # a universal maximum "safe speed" cannot be inferred from geometry.
            if speed>own.speed+.2:terms['rule6_speed']=-.04
        turn=wrap(course-own.heading)
        if risks and not urgent and abs(turn)>.1 and abs(self.previous_turn)>.1 and turn*self.previous_turn<0:
            terms['rule8_oscillation']=-.02
        self.previous_turn=turn if risks else 0
        for i,v,t,gap,(role,heading,original_speed) in risks:
            delta=wrap(course-heading)
            if role in ('head_on','give_way','overtaking') and unsafe:
                terms['rule13_16_keep_clear']=-.06
            if role=='head_on' and not urgent and not polygons:
                if delta<-.05 or (unsafe and delta<radians(15)):
                    terms['rule14_starboard']=-.06
            if role=='give_way' and unsafe:
                # Candidate relative velocity gives track-crossing time.
                from dataclasses import replace
                candidate=replace(own,heading=course,speed=speed)
                cx,cy=candidate.velocity;vx,vy=v.velocity
                from math import sin,cos
                lateral=(own.x-v.x)*cos(v.heading)-(own.y-v.y)*sin(v.heading)
                rate=(cx-vx)*cos(v.heading)-(cy-vy)*sin(v.heading)
                crossing=-lateral/rate if abs(rate)>1e-8 else -1
                ahead=(own.x-v.x+(cx-vx)*crossing)*sin(v.heading)+(own.y-v.y+(cy-vy)*crossing)*cos(v.heading)
                if 0<crossing<90 and ahead>0:terms['rule15_cross_ahead']=-.06
            if role in ('stand_on','overtaken'):
                if t>60 and not giveway and not polygons and not urgent and (abs(delta)>.15 or abs(speed-original_speed)>.4):
                    terms['rule17_hold']=-.02
                if urgent and unsafe:terms['rule17_emergency_action']=-.08
                relative=wrap(bearing(own,v)-own.heading)
                if role=='stand_on' and relative<0 and delta<-.05 and unsafe and not urgent and not polygons:
                    terms['rule17c_port']=-.04
        self.last=dict(scope='Power-driven vessels in sight; heuristic proxies',
                       risk_contacts=[i for i,*_ in risks],predicted_clearance_m=predicted,
                       emergency=urgent,penalties=terms,
                       violations=[key for key,value in terms.items() if value<0])
        return terms
