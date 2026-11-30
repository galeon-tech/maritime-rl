"""Conservative visibility routing around padded polygon bounding boxes."""
from dataclasses import replace
from heapq import heappop, heappush
from math import hypot
from .core import polygon_clearance, bearing, wrap


def route_to(start, goal, polygons, margin):
    """Return next waypoint and route length; no route returns (goal, infinity).

    Bounding-box corners are conservative detour candidates. This is geometric
    guidance only; the trajectory sampler still checks dynamics and traffic.
    """
    if not polygons:
        return goal, hypot(goal.x-start.x,goal.y-start.y)
    padding=start.radius+margin+10
    points=[start,goal]
    for poly in polygons:
        xs,ys=zip(*poly)
        for x,y in [(min(xs)-padding,min(ys)-padding),(min(xs)-padding,max(ys)+padding),
                    (max(xs)+padding,min(ys)-padding),(max(xs)+padding,max(ys)+padding)]:
            points.append(replace(start,x=x,y=y))
    # Prefer starboard when geometrically symmetric detours have equal length.
    points[2:]=sorted(points[2:],key=lambda p:(wrap(bearing(start,p)-start.heading)<0, abs(wrap(bearing(start,p)-start.heading))))
    edges=[[] for _ in points]
    for i,a in enumerate(points):
        for j in range(i+1,len(points)):
            b=points[j]
            if all(polygon_clearance(a,b,p)>=margin for p in polygons):
                distance=hypot(b.x-a.x,b.y-a.y)
                edges[i].append((j,distance));edges[j].append((i,distance))
    queue=[(0,0,None)]
    visited=set()
    while queue:
        distance,index,first=heappop(queue)
        if index in visited: continue
        visited.add(index)
        if index==1: return points[first],distance
        for nxt,cost in edges[index]:
            if nxt not in visited:
                heappush(queue,(distance+cost,nxt,nxt if first is None else first))
    return goal,float('inf')
