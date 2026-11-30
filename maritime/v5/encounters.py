"""Shared reward/evaluation predicates for power-driven vessels in sight.

Persistent duties and escalation are observable. All numeric thresholds are
research choices, not COLREG limits. Channel/status/visibility rules are absent.
"""
from dataclasses import dataclass
from math import hypot,sin,cos,radians
from ..core import wrap,bearing,cpa,step,advance,polygon_clearance,swept_clearance,Model
from ..planner import classify

FLAGS=('clearance_prediction','rule14_port','rule14_inaction','rule13_16_keep_clear','rule15_cross_ahead','rule17_hold','rule17c_port')
ROLES=('head_on','give_way','stand_on','overtaking','overtaken','obstacle')

@dataclass
class Encounter:
    role:str
    heading:float
    speed:float
    started:float
    escalated:bool=False

class Encounters:
    def __init__(self,margin=20.):self.margin=margin;self.states={};self.now=0
    def update(self,own,contacts,now):
        self.now=now
        for i,v in enumerate(contacts):
            dx,dy=v.x-own.x,v.y-own.y
            ovx,ovy=own.velocity;vx,vy=v.velocity
            opening=dx*(vx-ovx)+dy*(vy-ovy)>0
            t,d=cpa(own,v);risk=not opening and t<120 and d-own.radius-v.radius<2*self.margin
            if i in self.states and opening and hypot(dx,dy)>own.radius+v.radius+3*self.margin:
                del self.states[i]
            if i not in self.states and risk:
                self.states[i]=Encounter('obstacle' if v.speed<.2 else classify(own,v),own.heading,own.speed,now)
            if i in self.states and risk and t<25:
                self.states[i].escalated=True
    def features(self,own,max_contacts=8):
        values=[]
        for i in range(max_contacts):
            e=self.states.get(i)
            if e is None:values.extend([0.]*11);continue
            delta=wrap(e.heading-own.heading)
            values.extend([float(e.role==r) for r in ROLES]+[sin(delta),cos(delta),e.speed/4,min(10,(self.now-e.started)/120),float(e.escalated)])
        return values


def forecast(own,contacts,polygons,course,speed,model=Model(),horizon=90,after=None):
    """Swept clearances and track crossings under constant observed target motion.

`after` is a contingency command after the first two seconds of commitment.
Never supplies future scripted manoeuvres to the controller.
"""
    state=own;traffic=list(contacts);minimum=float('inf');gaps=[float('inf')]*len(contacts);ahead=set()
    for tick in range(horizon):
        ch,sp=after if after is not None and tick>=2 else (course,speed)
        nxt=step(state,ch,sp,1,model);following=[advance(v,1) for v in traffic]
        for p in polygons:minimum=min(minimum,polygon_clearance(state,nxt,p))
        for i,(v,vn) in enumerate(zip(traffic,following)):
            gap=swept_clearance(state,nxt,v,vn);minimum=min(minimum,gap);gaps[i]=min(gaps[i],gap)
            a=(state.x-v.x)*cos(v.heading)-(state.y-v.y)*sin(v.heading)
            b=(nxt.x-vn.x)*cos(v.heading)-(nxt.y-vn.y)*sin(v.heading)
            if a*b<=0 and abs(a-b)>1e-8:
                f=a/(a-b)
                dx=state.x-v.x+f*((nxt.x-vn.x)-(state.x-v.x))
                dy=state.y-v.y+f*((nxt.y-vn.y)-(state.y-v.y))
                along=dx*sin(v.heading)+dy*cos(v.heading)
                if 0<along<120:ahead.add(i)
        state,traffic=nxt,following
    return dict(minimum=minimum,contact_gaps=gaps,crosses_ahead=sorted(ahead))


def violations(encounters,own,contacts,polygons,course,speed,prediction,model=Model()):
    """Pure predicates used unchanged for rewards, filtering and evaluation.

Head-on passing convention persists after CPA improves. Crossing does not require
an arbitrary starboard turn: holding course and slowing to pass astern is valid.
Stand-on holding is suspended for an emergency, competing give-way duty or a
predicted polygon conflict. General polygon presence alone is not an exception.
"""
    flags=set();margin=encounters.margin
    emergency=any(e.escalated for e in encounters.states.values())
    giveway=any(e.role in ('head_on','give_way','overtaking') for e in encounters.states.values())
    polygon_danger=bool(polygons) and forecast(own,[],polygons,own.heading,own.speed,model,horizon=30)['minimum']<margin
    if prediction['minimum']<margin:flags.add('clearance_prediction')
    for i,e in encounters.states.items():
        delta=wrap(course-e.heading)
        if e.role=='head_on' and not emergency and not polygon_danger:
            if delta<radians(-2):flags.add('rule14_port')
            # A clear starboard alteration OR slowing substantially while still
            # preparing avoidance. The passing-side prohibition persists.
            if delta<radians(15) and speed>max(0,e.speed-.5) and prediction['contact_gaps'][i]<margin:
                flags.add('rule14_inaction')
        if e.role in ('head_on','give_way','overtaking') and prediction['contact_gaps'][i]<margin:
            flags.add('rule13_16_keep_clear')
        if e.role=='give_way' and i in prediction['crosses_ahead']:
            flags.add('rule15_cross_ahead')
        if e.role in ('stand_on','overtaken') and not emergency and not giveway and not polygon_danger:
            if abs(delta)>radians(3) or abs(speed-e.speed)>.2:flags.add('rule17_hold')
        if e.role=='stand_on' and not emergency and not polygon_danger:
            relative=wrap(bearing(own,contacts[i])-own.heading)
            if relative<0 and delta<radians(-3):flags.add('rule17c_port')
    return sorted(flags)
