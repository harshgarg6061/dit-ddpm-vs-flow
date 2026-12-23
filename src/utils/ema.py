#ema:exponential moving average it kinda averages the paramters resulted from iterations and their weights keep decreasing exponentially
#the ema model is exactly same as model with just with averaged weights
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import copy

class EMA(nn.Module):
    def __init__(self,model:nn.Module,decay:float=0.9999,warmup_steps:int=0):
        super().__init__()
        self.ema_model=copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.decay=decay
        self.warmup_steps=warmup_steps
        self.num_updates=0

    @torch.no_grad()
    def update(self,model:nn.Module):
        self.num_updates+=1
        if(self.warmup_steps>0):
            d=self.decay*min(1.0,self.num_updates/self.warmup_steps)
        else: d=self.decay
        for ema_p,model_p in zip(self.ema_model.parameters(),model.parameters()):
            ema_p.lerp_(model_p.detach(),1.0-d)#see syntax

        for ema_b,model_b in zip(self.ema_model.buffers(),model.buffers()):#we copy non learnable parameters into ema_model
            ema_b.copy_(model_b.detach())

    def state_dict(self)->dict:#it saves current progress in a dictionary
        return {
            "ema_model":self.ema_model.state_dict(),
            "decay":self.decay,
            "warmup_steps":self.warmup_steps,
            "num_updates":self.num_updates
        }

    def load_state_dict(self, state_dict):#it puts back progressed values into the model
        self.ema_model.load_state_dict(state_dict["ema_model"])
        self.decay = state_dict.get("decay", self.decay)
        self.warmup_steps = state_dict.get("warmup_steps", self.warmup_steps)
        self.num_updates = state_dict.get("num_updates", 0)    
