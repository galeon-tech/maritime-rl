"""Audit/filter an existing planner without changing its policy or observation."""
from collections import Counter
from ..core import Model
from .encounters import Encounters
from .control import filter_action

class AuditedPlanner:
    def __init__(self,planner,model=Model(),margin=20.,shield=True):
        self.planner=planner;self.model=model;self.encounters=Encounters(margin);self.shield=shield
        self.elapsed=0;self.diagnostics={};self.interventions=0;self.infeasible=0
        self.proposed_counts=Counter();self.executed_counts=Counter()
    def plan(self,own,target,goal,polygons=(),others=()):
        course,speed,role,infeasible=self.planner.plan(own,target,goal,polygons,others=others)
        contacts=[target,*others];self.encounters.update(own,contacts,self.elapsed)
        decision=filter_action(self.encounters,own,contacts,goal,polygons,course,speed,self.model,self.shield)
        self.interventions+=decision['intervened'];self.infeasible+=decision['infeasible']
        self.proposed_counts.update(decision['proposed']['violations']);self.executed_counts.update(decision['executed']['violations'])
        self.diagnostics=dict(reason='v5_filtered' if decision['intervened'] else 'v5_audited',contacts=[],focus_contact=None,upstream_infeasible=infeasible,v5=decision)
        self.elapsed+=2
        return decision['executed']['course'],decision['executed']['speed'],role,decision['infeasible'] if self.shield else infeasible
    def summary(self):
        return dict(enabled=self.shield,interventions=self.interventions,infeasible_decisions=self.infeasible,
                    proposed_violations=dict(self.proposed_counts),executed_violations=dict(self.executed_counts),
                    scope='V5 shared command/forecast predicates, not independent legal certification')


def annotate(result,audited,budget):
    from .encounters import FLAGS
    result['evaluation_protocol']='v5'
    result['mission_budget']=budget;result['safety_filter']=audited.summary()
    result['legacy_rule_checks']=result['rule_checks']
    result['rule_checks']={flag:audited.executed_counts[flag]==0 for flag in FLAGS}
    result['monitor_scope']='V5 executed-command/forecast checks (absence of flags is not a compliance pass)'
    result['replay_input']['evaluation_protocol']='v5'
    result['replay_input']['shield']=audited.shield
    return result
