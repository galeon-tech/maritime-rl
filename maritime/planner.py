"""Encounter-state policy and dynamics-constrained receding-horizon search.

Contact slots must remain stable during a run. Rules and escalation thresholds
are research approximations for power-driven vessels in sight, not certification.
"""
from math import radians, hypot, pi
from .routing import route_to
from .core import bearing, wrap, cpa, step, advance, swept_clearance, polygon_clearance, Model


def classify(own, target):
    relative = wrap(bearing(own,target)-own.heading)
    other_view = abs(wrap(bearing(target,own)-target.heading))
    if other_view > radians(112.5) and own.speed > target.speed:
        return 'overtaking'
    if abs(relative) > radians(112.5) and target.speed > own.speed:
        return 'overtaken'
    if abs(relative) < radians(15) and abs(abs(wrap(target.heading-own.heading))-pi) < radians(20):
        return 'head_on'
    return 'give_way' if 0 < relative < radians(112.5) else 'stand_on'


class Planner:
    def __init__(self, margin=20.0, horizon=80, mode='sampling', model=Model(), cruise_speed=3.0):
        self.model = model
        self.cruise_speed = min(cruise_speed, model.max_speed)
        self.margin, self.horizon, self.mode = margin, horizon, mode
        self.role = None
        self.original_heading = None
        self.original_speed = None
        self.previous_course = None
        self.encounters = {}
        self.escalated = set()
        self.diagnostics = {}

    def rollout(self, own, contacts, goal, polygons, course, speed, hold_checks=False):
        """All-contact swept checking. Stand-on deferral has a bounded lookahead.

        A non-escalated stand-on contact is checked over the next control period;
        secondary contacts and polygons always get the full prediction horizon.
        This preserves the explicit Rule-17 research trigger, not a safety proof.
        """
        vessel, traffic = own, list(contacts)
        minimum = float('inf')
        for tick in range(self.horizon):
            nxt = step(vessel, course, speed, 1, self.model)
            following = [advance(v, 1) for v in traffic]
            clearances = [polygon_clearance(vessel, nxt, p) for p in polygons]
            for index, (v, vn) in enumerate(zip(traffic, following)):
                if hold_checks and index == self.focus and tick >= 2:
                    continue
                clearances.append(swept_clearance(vessel, nxt, v, vn))
            clearance = min(clearances, default=float('inf'))
            minimum = min(minimum, clearance)
            if clearance < self.margin:
                return False, minimum, nxt, tick + 1
            vessel, traffic = nxt, following
            if hypot(vessel.x-goal.x, vessel.y-goal.y) < 10:
                break
        return True, minimum, vessel, tick + 1

    def plan(self, own, target, goal, polygons=(), others=()):
        waypoint, _ = route_to(own, goal, polygons if self.mode == 'sampling' else (), self.margin)
        route = bearing(own, waypoint)
        contacts = [target, *others]
        active, reports = [], []
        for index, contact in enumerate(contacts):
            t, d = cpa(own, contact)
            distance = hypot(contact.x-own.x, contact.y-own.y)
            risk = t < 2*self.horizon and d < self.margin+own.radius+contact.radius
            opening = sum((b-a)*(vb-va) for a,b,va,vb in zip(
                (own.x,own.y),(contact.x,contact.y),own.velocity,contact.velocity)) > 0
            if index not in self.encounters and risk:
                role = 'obstacle' if contact.speed == 0 else classify(own, contact)
                self.encounters[index] = (role, own.heading, own.speed)
            if index in self.encounters and opening and distance > self.margin+own.radius+contact.radius+40:
                del self.encounters[index]
                self.escalated.discard(index)
            role = self.encounters.get(index, ('clear',))[0]
            if role in ('stand_on','overtaken') and risk and t < (75 if role == 'overtaken' else 40):
                self.escalated.add(index)
            # Once avoiding a non-yielding vessel, do not undo the manoeuvre just
            # because its first effect improved CPA. Clear only when opening/clear.
            emergency = index in self.escalated
            reports.append(dict(contact=f'T{index+1}', role=role, tcpa_s=t,
                                predicted_hull_clearance_m=d-own.radius-contact.radius,
                                risk=risk, escalation=emergency))
            if role != 'clear':
                # Resolve immediate escalations, then give-way duties, then holds.
                priority = 0 if emergency else (1 if role in ('head_on','give_way','overtaking','obstacle') else 2)
                active.append((priority, t, index))
        self.focus = min(active)[2] if active else None
        state = self.encounters.get(self.focus)
        self.role = state[0] if state else None
        self.original_heading = state[1] if state else None
        self.original_speed = state[2] if state else None
        role = self.role or 'clear'
        self.diagnostics = dict(contacts=reports, focus_contact=None if self.focus is None else f'T{self.focus+1}',
                                reason='candidate_search', feasible_candidates=0)
        if self.mode == 'waypoint':
            self.diagnostics['reason'] = 'unprotected_waypoint_baseline'
            return route, self.cruise_speed, 'waypoint', False
        emergency = any(r['escalation'] for r in reports)
        must_give_way = any(r['role'] in ('head_on','give_way') for r in reports)
        if role in ('stand_on','overtaken') and not emergency and not must_give_way:
            safe, _, _, _ = self.rollout(own, contacts, goal, polygons,
                                         self.original_heading, self.original_speed, hold_checks=True)
            if safe:
                self.diagnostics['reason'] = 'stand_on_hold'
                return self.original_heading, self.original_speed, role, False
            self.diagnostics['reason'] = 'hold_blocked_by_safety_check'
        reference = self.original_heading if state else route
        if self.mode == 'cpa':
            self.diagnostics['reason'] = 'unprotected_cpa_baseline'
            return (wrap(reference+radians(45)), min(2.0,self.cruise_speed), role, False) if state else (route,self.cruise_speed,role,False)
        offsets = [0,15,30,45,60,90,-15,-30,-60,-90]
        if must_give_way or emergency:
            offsets = [15,30,45,60,90]
        candidates = []
        for offset in offsets:
            course = wrap(reference+radians(offset))
            for speed in (0.0,self.cruise_speed/2,self.cruise_speed):
                safe, minimum, vessel, duration = self.rollout(own, contacts, waypoint, polygons, course, speed)
                if safe:
                    _, remaining = route_to(vessel, goal, polygons, self.margin)
                    if remaining == float('inf'): continue
                    cost = remaining + .2*duration + 10*abs(wrap(course-route))
                    if self.previous_course is not None:
                        cost += 12*abs(wrap(course-self.previous_course))
                    # Prefer breathing room, saturating at twice the configured margin.
                    cost += 30*max(0, 2*self.margin-minimum)/max(1,self.margin)
                    candidates.append((cost,course,speed,minimum))
        self.diagnostics['feasible_candidates'] = len(candidates)
        if not candidates:
            self.diagnostics['reason'] = 'no_feasible_sample'
            return own.heading,0.0,role,True
        _, course,speed,minimum = min(candidates)
        self.diagnostics['predicted_minimum_clearance_m'] = minimum
        self.previous_course = course
        return course,speed,role,False
