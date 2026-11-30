from maritime.v6.evaluate import rollout as v6_rollout
from .metrics import approaches


def rollout(policy,config,shield=True,name='evaluation'):
    result=v6_rollout(policy,config,shield,name)
    result['policy_version']='v7'
    result['approaches']=approaches(result['trace'])
    for frame in result['trace']:
        frame['role']=frame['role'].replace('v6','v7')
    return result
