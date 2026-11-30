from dataclasses import asdict, replace
from math import pi, hypot, radians
from time import perf_counter
from .core import Vessel, step, advance, swept_clearance, polygon_clearance, wrap, Model, clip, cpa, advance_scene, apply_maneuvers
from .planner import Planner


def scenarios():
    return {
        'secondary_head_on': (Vessel(0,0,0), Vessel(1000,1000,0,0), Vessel(0,600,0), []),
        'stand_on_obstruction': (Vessel(0,0,0), Vessel(-150,150,pi/2), Vessel(0,600,0), [[(-12,65),(12,65),(12,95),(-12,95)]]),
        'traffic_turn': (Vessel(0,0,0), Vessel(120,180,0,0), Vessel(0,600,0), []),
        'multi_crossing': (Vessel(0,0,0), Vessel(150,150,-pi/2), Vessel(0,600,0), []),
        'multi_head_on': (Vessel(0,0,0), Vessel(0,300,pi), Vessel(0,600,0), []),
        'head_on': (Vessel(0,0,0), Vessel(0,300,pi), Vessel(0,600,0), []),
        'crossing_give_way': (Vessel(0,0,0), Vessel(150,150,-pi/2), Vessel(0,600,0), []),
        'crossing_stand_on': (Vessel(0,0,0), Vessel(-150,150,pi/2), Vessel(0,600,0), []),
        'overtaking': (Vessel(0,0,0), Vessel(0,100,0,1.5), Vessel(0,600,0), []),
        'being_overtaken': (Vessel(0,0,0), Vessel(0,-100,0,4), Vessel(0,600,0), []),
        'static_obstacle': (Vessel(0,0,0), Vessel(0,150,0,0, radius=8), Vessel(0,600,0), []),
        'exclusion': (Vessel(0,0,0), Vessel(1000,1000,0,0), Vessel(0,600,0),
                      [[(-15,130),(15,130),(15,170),(-15,170)]]),
        'clear': (Vessel(0,0,0), Vessel(1000,1000,0,0), Vessel(0,600,0), []),
    }


def evaluate(trace, initial, encounter):
    """Checks physical trajectories, not planner role labels. Scoped proxies only."""
    headings = [wrap(row['own']['heading']-initial.heading) for row in trace]
    result = {}
    if encounter in ('head_on','crossing_give_way'):
        result['substantial_starboard_turn'] = max(headings, default=0) >= radians(15)
        result['no_initial_port_turn'] = next((h >= 0 for h in headings if abs(h)>radians(2)), True)
    if encounter == 'crossing_give_way':
        # At ownship crossing target's east-west track, it must be astern (east).
        crossings = [r for r in trace if r['own']['y'] >= 150]
        result['passes_astern'] = bool(crossings) and crossings[0]['own']['x'] > crossings[0]['target']['x']
    if encounter in ('crossing_stand_on','being_overtaken'):
        early = [r for r in trace if r['time'] <= 10]
        result['initial_course_speed_held'] = all(abs(wrap(r['own']['heading']-initial.heading)) < radians(2)
                                               and abs(r['own']['speed']-initial.speed)<0.1 for r in early)
    return result


def run(name, mode='sampling', limit=300, margin=20, variant=0, config=None, model=Model(), cruise_speed=3.0, horizon=80, policy=None, navigation_monitor=False):
    own,target,goal,polygons = scenarios()[name] if config is None else (
        Vessel(**config['own']), Vessel(**config['target']), Vessel(**config['goal']), config.get('polygons',[]))
    if not isinstance(limit, int) or limit < 1 or horizon < 1:
        raise ValueError('Positive simulation limit and horizon required')
    # Deterministic speed variation; scenario geometry remains fixed.
    if variant:
        target = replace(target, speed=max(0,target.speed+variant))
    extras = [Vessel(**v) for v in config['extras']] if config is not None and 'extras' in config else extra_targets(name)
    maneuvers = config.get('maneuvers', []) if config is not None else scenario_maneuvers(name)
    manifest = dict(own=asdict(own), target=asdict(target), goal=asdict(goal), polygons=polygons,
                    extras=[asdict(v) for v in extras], maneuvers=maneuvers)
    behaviors=config.get('traffic_behaviors',[]) if config else []
    if behaviors:manifest['traffic_behaviors']=behaviors
    initial_extras = list(extras)
    initial = own
    initial_target = target
    planner = policy if policy is not None else Planner(margin=margin,mode=mode,model=model,cruise_speed=cruise_speed,horizon=horizon)
    trace, runtimes, events = [], [], []
    from .navigation_rules import NavigationRules
    rules = NavigationRules(model,margin) if navigation_monitor else None
    rule_counts = {}
    rule_decision = {}
    active_events = set()
    near_distance = max(margin*1.5, margin+10)
    minimum, path, fallbacks = float('inf'),0.0,0
    reached = False
    for tick in range(limit):
        traffic = [target, *extras]
        for change in maneuvers:
            if change['time'] == tick:
                index = change['contact']
                traffic=apply_maneuvers(traffic,[change],tick)
                events.append(dict(time=tick, kind='traffic_manoeuvre', contact=f'T{index+1}'))
        target, extras = traffic[0], traffic[1:]
        if tick % 2 == 0:
            start = perf_counter()
            course,speed,role,infeasible = planner.plan(own,target,goal,polygons,others=extras)
            runtimes.append(perf_counter()-start)
            fallbacks += int(infeasible)
            if rules is not None:
                rules.assess(own,[target,*extras],course,speed,polygons)
                rule_decision = rules.last
                for key in rule_decision['violations']:
                    rule_counts[key] = rule_counts.get(key,0)+1
            if infeasible:
                events.append(dict(time=tick, kind='infeasible_replan', contact=None))
        from .traffic import react
        traffic=react([target,*extras],own,behaviors)
        target,extras=traffic[0],traffic[1:]
        steering_command = clip(1.5*wrap(course-own.heading)-.8*own.yaw_rate,-model.max_steering,model.max_steering)
        acceleration_command = clip(speed-own.speed,-model.deceleration,model.acceleration)
        nxt,following,clearances=advance_scene(own,[target,*extras],polygons,course,speed,model)
        onxt,extra_next=following[0],following[1:]
        nearest = min(clearances, key=clearances.get)
        clearance = clearances[nearest]
        current_events = set()
        for contact, distance in clearances.items():
            for kind, threshold in [('near_miss',near_distance),('margin_breach',margin),('collision',0)]:
                if distance < threshold or (kind == 'collision' and distance <= 0):
                    key = (kind,contact)
                    current_events.add(key)
                    if key not in active_events:
                        events.append(dict(time=tick+1,kind=kind,contact=contact,clearance_m=distance))
        active_events = current_events
        extras = extra_next
        minimum = min(minimum,clearance)
        path += hypot(nxt.x-own.x,nxt.y-own.y)
        own,target = nxt,onxt
        trace.append(dict(time=tick+1,own=asdict(own),target=asdict(target),
                          targets=[asdict(target),*[asdict(v) for v in extras]],steering_command=steering_command,acceleration_command=acceleration_command,
                          course=course,speed=speed,role=role,infeasible=infeasible,clearance_m=clearance,
                          nearest_contact=nearest,clearances_m=clearances,decision=planner.diagnostics,navigation_rules=rule_decision))
        if clearance <= 0:
            break
        if hypot(own.x-goal.x,own.y-goal.y)<10:
            reached=True
            break
    ordered = sorted(runtimes)
    canonical = manifest == scenario_config(name) and model == Model() and cruise_speed == 3 and margin == 20 and horizon == 80
    checks = evaluate(trace,initial,name) if canonical else {}
    scope = 'Canonical scenario checks' if checks else 'Not evaluated: no applicable canonical checks'
    return dict(scenario=name,planner=mode,variant=variant,reached=reached,
                initial=asdict(initial),initial_target=asdict(initial_target),initial_targets=[asdict(initial_target),*[asdict(v) for v in initial_extras]],goal=asdict(goal),
                polygons=polygons,margin_m=margin,model=asdict(model),cruise_speed=cruise_speed,horizon=horizon,
                collision=minimum<=0,minimum_clearance_m=minimum,margin_violation=minimum<margin,
                elapsed_s=len(trace),path_m=path,infeasible_replans=fallbacks,
                timeout=not reached and minimum>0,
                steering_travel_rad=sum(abs(b['own']['steering']-a['own']['steering']) for a,b in zip(trace,trace[1:])),
                route_overhead_m=path-hypot(goal.x-initial.x,goal.y-initial.y),
                runtime_p95_ms=1000*ordered[min(len(ordered)-1,int(.95*len(ordered)))],
                navigation_rule_counts=rule_counts,rule_checks=checks,monitor_scope=scope,trace=trace,events=events,near_miss_threshold_m=near_distance,
                near_miss_entries=sum(e['kind']=='near_miss' for e in events),
                replay_input=dict(name=name,mode=mode,limit=limit,margin=margin,config=manifest,
                                  model=asdict(model),cruise_speed=cruise_speed,horizon=horizon,navigation_monitor=navigation_monitor))


def extra_targets(name):
    if name == 'secondary_head_on':
        return [Vessel(0,300,pi)]
    if name == 'multi_crossing':
        return [Vessel(-200,300,pi/2,2), Vessel(80,400,pi,1.5)]
    if name == 'multi_head_on':
        return [Vessel(100,260,-pi/2,1.5)]
    return []


def scenario_maneuvers(name):
    # The planner does not know these future course/speed changes.
    return [dict(time=20,contact=0,heading=-pi/2,speed=3)] if name == 'traffic_turn' else []


def stress_config(seed):
    """Reproducible synthetic stress cases, not a held-out validation claim."""
    from random import Random
    from math import sin, cos, atan2
    rng = Random(seed)
    own = Vessel(0,0,0,rng.uniform(1.5,3.5))
    contacts = []
    # Aim traffic toward different points along the route with timing variation.
    for _ in range(rng.randint(2,5)):
        angle, distance = rng.uniform(-pi,pi), rng.uniform(100,350)
        x,y = sin(angle)*distance, 200+cos(angle)*distance
        contacts.append(Vessel(x,y,atan2(-x,rng.uniform(80,320)-y),rng.uniform(.5,4)))
    return dict(own=asdict(own),target=asdict(contacts[0]),extras=[asdict(v) for v in contacts[1:]],
                goal=asdict(Vessel(0,600,0)),polygons=[],maneuvers=[])


def scenario_config(name):
    own,target,goal,polygons=scenarios()[name]
    return dict(own=asdict(own),target=asdict(target),goal=asdict(goal),polygons=polygons,
                extras=[asdict(v) for v in extra_targets(name)],maneuvers=scenario_maneuvers(name))


def add_projections(result):
    model=Model(**result['model'])
    for row in result['trace']:
        state=Vessel(**row['own'])
        row['projection']=[[state.x,state.y]]
        for tick in range(40):
            state=step(state,row['course'],row['speed'],1,model)
            if tick%4==3: row['projection'].append([state.x,state.y])
    return result
