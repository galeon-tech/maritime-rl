"""Bounded adaptive curriculum; training outcomes only, never test outcomes."""
import json
from collections import deque
from stable_baselines3.common.callbacks import BaseCallback

# Minimum and maximum residence in each stage. Maximum avoids starvation of
# advanced traffic, but a deadline transition is NOT a mastery claim.
MIN_STEPS=[16384,32768,49152,65536]
MAX_STEPS=[32768,65536,98304,131072]


class AdaptiveCurriculum(BaseCallback):
    def __init__(self,directory):
        super().__init__();self.directory=directory;self.stage=0;self.entered=0
        self.recent=deque(maxlen=100);self.transitions=[]
    def _on_step(self):
        for info,done in zip(self.locals['infos'],self.locals['dones']):
            if done and info.get('curriculum_difficulty')==self.stage:
                self.recent.append((info['reached'],info['collision'],info['margin_violation']))
        if self.stage<4:
            elapsed=self.num_timesteps-self.entered
            arrival=sum(r[0] for r in self.recent)/max(1,len(self.recent))
            collision=sum(r[1] for r in self.recent)/max(1,len(self.recent))
            safe=sum(r[0] and not r[2] for r in self.recent)/max(1,len(self.recent))
            ready=len(self.recent)>=60 and arrival>=.75 and collision<=.1 and safe>=.6
            if elapsed>=MAX_STEPS[self.stage] or (elapsed>=MIN_STEPS[self.stage] and ready):
                row=dict(step=self.num_timesteps,from_stage=self.stage,to_stage=self.stage+1,
                         reason='readiness' if ready else 'residence_deadline',episodes=len(self.recent),arrival=arrival,collision=collision,safe=safe)
                self.transitions.append(row);print(json.dumps(dict(curriculum=row)),flush=True)
                self.stage+=1;self.entered=self.num_timesteps;self.recent.clear()
                self.training_env.env_method('set_wrapper_attr','curriculum_stage',self.stage)
        return True
    def _on_training_end(self):
        (self.directory/'curriculum.json').write_text(json.dumps(dict(transitions=self.transitions,min_steps=MIN_STEPS,max_steps=MAX_STEPS,easier_case_fraction=.25,scope='Training-only readiness with residence deadlines; not test-set promotion'),indent=2))
