"""SI units; x east, y north, heading clockwise from north (radians)."""
from dataclasses import dataclass, replace
from math import sin, cos, atan2, hypot, pi


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def clip(x, low, high):
    return max(low, min(high, x))


@dataclass(frozen=True)
class Vessel:
    x: float
    y: float
    heading: float
    speed: float = 3.0
    yaw_rate: float = 0.0
    steering: float = 0.0
    radius: float = 3.0  # conservative enclosing hull disk, metres

    @property
    def velocity(self):
        return self.speed * sin(self.heading), self.speed * cos(self.heading)


@dataclass(frozen=True)
class Model:
    max_speed: float = 4.0
    acceleration: float = 0.25
    deceleration: float = 0.35
    max_steering: float = 0.55
    steering_rate: float = 0.12
    yaw_gain: float = 0.055
    yaw_time: float = 2.0


def step(v, course, speed, dt, model=Model()):
    """Reduced planar outboard response, not calibrated hydrodynamics.

    Course/speed controller drives a rate-limited steering actuator and bounded
    longitudinal acceleration. Steering produces yaw only with forward speed.
    No reverse, sway, environmental forces or instantaneous pivoting.
    """
    if dt <= 0:
        raise ValueError('dt must be positive')
    target = clip(1.5 * wrap(course - v.heading) - 0.8 * v.yaw_rate,
                  -model.max_steering, model.max_steering)
    steering = v.steering + clip(target - v.steering,
                                -model.steering_rate * dt, model.steering_rate * dt)
    u = v.speed + clip(clip(speed, 0, model.max_speed) - v.speed,
                       -model.deceleration * dt, model.acceleration * dt)
    r_target = model.yaw_gain * u * steering
    r = v.yaw_rate + (r_target - v.yaw_rate) * min(1, dt / model.yaw_time)
    h = wrap(v.heading + (v.yaw_rate + r) * dt / 2)
    mid = v.heading + wrap(h - v.heading) / 2
    distance = (v.speed + u) * dt / 2
    return replace(v, x=v.x + distance * sin(mid), y=v.y + distance * cos(mid),
                   heading=h, speed=u, yaw_rate=r, steering=steering)


def advance(v, dt):
    vx, vy = v.velocity
    return replace(v, x=v.x + vx * dt, y=v.y + vy * dt)


def bearing(a, b):
    return atan2(b.x - a.x, b.y - a.y)


def cpa(a, b):
    ax, ay = a.velocity
    bx, by = b.velocity
    dx, dy, vx, vy = b.x-a.x, b.y-a.y, bx-ax, by-ay
    t = max(0, -(dx*vx + dy*vy) / max(vx*vx + vy*vy, 1e-12))
    return t, hypot(dx+vx*t, dy+vy*t)


def swept_clearance(a, an, b, bn):
    """Minimum disk clearance along relative linear substep; prevents tunnelling."""
    dx, dy = a.x-b.x, a.y-b.y
    vx, vy = an.x-bn.x-dx, an.y-bn.y-dy
    t = clip(-(dx*vx+dy*vy)/max(vx*vx+vy*vy, 1e-12), 0, 1)
    return hypot(dx+t*vx, dy+t*vy)-a.radius-b.radius


def point_segment_distance(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    t = clip(((p[0]-a[0])*dx+(p[1]-a[1])*dy)/max(dx*dx+dy*dy, 1e-12), 0, 1)
    return hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


def inside(p, poly):
    result = False
    for a, b in zip(poly, poly[1:]+poly[:1]):
        if (a[1] > p[1]) != (b[1] > p[1]):
            if p[0] < (b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]:
                result = not result
    return result


def polygon_clearance(a, b, poly):
    """Swept disk vs polygon, including edge crossing and containment."""
    p, q = (a.x, a.y), (b.x, b.y)
    if inside(p, poly) or inside(q, poly):
        return -a.radius
    def cross(u,v,w):
        return (v[0]-u[0])*(w[1]-u[1])-(v[1]-u[1])*(w[0]-u[0])
    distance = float('inf')
    for u, v in zip(poly, poly[1:]+poly[:1]):
        # Bounding boxes disambiguate collinear disjoint segments.
        overlap = (max(min(p[0],q[0]),min(u[0],v[0])) <= min(max(p[0],q[0]),max(u[0],v[0])) and
                   max(min(p[1],q[1]),min(u[1],v[1])) <= min(max(p[1],q[1]),max(u[1],v[1])))
        if overlap and cross(p,q,u)*cross(p,q,v) <= 0 and cross(u,v,p)*cross(u,v,q) <= 0:
            return -a.radius
        distance = min(distance, point_segment_distance(p,u,v), point_segment_distance(q,u,v),
                       point_segment_distance(u,p,q), point_segment_distance(v,p,q))
    return distance-a.radius


def advance_scene(own, contacts, polygons, course, speed, model=Model()):
    """One authoritative one-second physics/collision transition for every policy."""
    nxt=step(own,course,speed,1,model)
    following=[advance(v,1) for v in contacts]
    clearances={f'T{i+1}':swept_clearance(own,nxt,v,n) for i,(v,n) in enumerate(zip(contacts,following))}
    clearances.update({f'P{i+1}':polygon_clearance(own,nxt,p) for i,p in enumerate(polygons)})
    return nxt,following,clearances


def apply_maneuvers(contacts, maneuvers, time):
    contacts=list(contacts)
    for change in maneuvers:
        if change['time']==time:
            i=change['contact']
            contacts[i]=replace(contacts[i],heading=change['heading'],speed=change['speed'])
    return contacts
