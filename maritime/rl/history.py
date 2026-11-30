"""Record all episode summaries, periodic weights and sampled real trajectories."""
import copy
import json
from dataclasses import asdict
from pathlib import Path
from stable_baselines3.common.callbacks import BaseCallback
from .env import command
from ..core import Vessel,Model,clip,wrap


class History(BaseCallback):
    def __init__(self,directory,interval=16384,matched_step=None):
        self.matched_step=matched_step
        super().__init__();self.directory=Path(directory);self.interval=interval
        self.rows=[];self.checkpoints=[];self.states=[];self.last_bucket=-1
    def state(self,i):
        def attr(name):return self.training_env.get_attr(name,indices=i)[0]
        bucket=self.num_timesteps//self.interval
        selected=i==0 and bucket!=self.last_bucket
        if selected:self.last_bucket=bucket
        return dict(config=copy.deepcopy(attr('config')),case_seed=attr('case_seed'),curriculum_stage=attr('curriculum_stage'),start_step=self.num_timesteps,
                    total_reward=0.,reward_terms={},frames=[] if selected else None,previous=attr('own'))
    def _on_training_start(self):
        self.directory.mkdir(parents=True,exist_ok=True)
        (self.directory/'samples').mkdir(exist_ok=True)
        self.states=[self.state(i) for i in range(self.training_env.num_envs)]
        self.snapshot()
    def snapshot(self):
        steps=self.num_timesteps
        if any(c['steps']==steps for c in self.checkpoints):return
        name=f'checkpoint-{steps}.zip';self.model.save(self.directory/name)
        self.checkpoints.append(dict(steps=steps,file=name))
    def _on_rollout_start(self):
        if self.num_timesteps%self.interval==0 or self.num_timesteps==self.matched_step:self.snapshot()
    def _on_step(self):
        for i,(info,done) in enumerate(zip(self.locals['infos'],self.locals['dones'])):
            state=self.states[i];state['total_reward']+=float(self.locals['rewards'][i])
            for k,v in info['reward_terms'].items():state['reward_terms'][k]=state['reward_terms'].get(k,0)+v
            if state['frames'] is not None:
                action=self.locals['clipped_actions'][i]
                decision=info.get('decision')
                if decision:
                    course,speed=decision['executed']['course'],decision['executed']['speed']
                else:
                    course,speed=command(action,state['previous'],Vessel(**state['config']['goal']))
                for frame in info['transition_trace']:
                    old=state['previous'];nearest=min(frame['clearances_m'],key=frame['clearances_m'].get)
                    state['frames'].append(dict(time=len(state['frames'])+1,training_steps=self.num_timesteps,own=frame['own'],target=frame['targets'][0],targets=frame['targets'],
                        course=course,speed=speed,role='filtered training exploration' if decision and decision['intervened'] else 'training exploration',infeasible=bool(decision and decision['infeasible']),
                        safety_decision=copy.deepcopy(decision),
                        clearance_m=frame['clearances_m'][nearest],nearest_contact=nearest,
                        steering_command=clip(1.5*wrap(course-old.heading)-.8*old.yaw_rate,-.55,.55),
                        acceleration_command=clip(speed-old.speed,-.35,.25)))
                    state['previous']=Vessel(**frame['own'])
            if done:
                index=len(self.rows)
                row=dict(difficulty=state['config'].get('generator_metadata',{}).get('difficulty'),episode=index,curriculum_stage=state['curriculum_stage'],steps=self.num_timesteps,start_step=state['start_step'],case_seed=state['case_seed'],
                         total_reward=state['total_reward'],reward_terms=state['reward_terms'],
                         reached=info['reached'],collision=info['collision'],margin_violation=info['margin_violation'],
                         elapsed_s=info['elapsed_s'],minimum_clearance_m=info['minimum_clearance_m'],sample=None)
                if state['frames'] is not None:
                    cfg=state['config'];name=f'episode-{index}.json';row['sample']=name
                    result=dict(scenario='training_episode',planner='ppo',initial=cfg['own'],initial_target=cfg['target'],
                         initial_targets=[cfg['target'],*cfg.get('extras',[])],goal=cfg['goal'],polygons=cfg.get('polygons',[]),
                         model=asdict(Model()),margin_m=20,trace=state['frames'],events=[],near_miss_entries=0,
                         reached=info['reached'],collision=info['collision'],margin_violation=info['margin_violation'],
                         elapsed_s=info['elapsed_s'],minimum_clearance_m=info['minimum_clearance_m'],infeasible_replans=0,
                         rule_checks={},monitor_scope='Not evaluated: recorded stochastic training episode',
                         source='actual_training_episode',episode=index,training_start_step=state['start_step'],training_steps=self.num_timesteps,
                         total_reward=state['total_reward'],reward_terms=state['reward_terms'],
                         mission_budget=info.get('mission_budget'),evaluation_protocol='v5' if decision else 'legacy')
                    (self.directory/'samples'/name).write_text(json.dumps(result,allow_nan=False))
                self.rows.append(row)
                self.states[i]=self.state(i)
        return True
    def _on_training_end(self):
        self.snapshot()
        (self.directory/'history.json').write_text(json.dumps(dict(checkpoints=self.checkpoints,episodes=self.rows,
            scope='All completed episode summaries, sampled actual trajectories, and periodic weights. Partial episodes at training end omitted.'),allow_nan=False))
