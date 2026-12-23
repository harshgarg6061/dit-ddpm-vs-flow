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

'''if __name__ == "__main__":
    import torch
    import torch.nn as nn

    # 1. Init, Isolation & Frozen Contract
    class TinyNet(nn.Module):
        def __init__(self, init_val: float):
            super().__init__()
            self.fc = nn.Linear(4, 4, bias=False)
            nn.init.constant_(self.fc.weight, init_val)
            self.register_buffer("step_buf", torch.tensor([0.0]))

    model = TinyNet(1.0)
    ema = EMA(model, decay=0.9, warmup_steps=0)

    assert not ema.ema_model.training, "ema_model must be in eval() mode"
    assert all(not p.requires_grad for p in ema.ema_model.parameters()), "ema_model params must have requires_grad=False"
    assert torch.allclose(ema.ema_model.fc.weight, torch.ones(4, 4)), "EMA did not copy initial weights"

    with torch.no_grad():
        model.fc.weight.fill_(2.0)
        model.step_buf.fill_(7.0)
    assert torch.allclose(ema.ema_model.fc.weight, torch.ones(4, 4)), "Mutating model mutated ema_model (missing deepcopy)"

    # 2. Exact Constant-Decay Math & Buffer Sync
    # Update 1: 0.9 * 1.0 + 0.1 * 2.0 = 1.1
    # Update 2: 0.9 * 1.1 + 0.1 * 2.0 = 1.19
    ema.update(model)
    assert torch.allclose(ema.ema_model.fc.weight, torch.full((4, 4), 1.1), atol=1e-6), "Update 1 EMA math wrong"
    assert torch.equal(ema.ema_model.step_buf, torch.tensor([7.0])), "EMA failed to sync model buffers"

    ema.update(model)
    assert torch.allclose(ema.ema_model.fc.weight, torch.full((4, 4), 1.19), atol=1e-6), "Update 2 EMA math wrong"
    assert ema.num_updates == 2, f"Expected num_updates=2, got {ema.num_updates}"

    # 3. Linear Warmup Math (decay=0.9, warmup_steps=2)
    # Update 1 (d=0.45): 0.45 * 0.0 + 0.55 * 10.0 = 5.5
    # Update 2 (d=0.90): 0.90 * 5.5 + 0.10 * 10.0 = 5.95
    model_w = TinyNet(0.0)
    ema_w = EMA(model_w, decay=0.9, warmup_steps=2)
    with torch.no_grad():
        model_w.fc.weight.fill_(10.0)

    ema_w.update(model_w)
    assert torch.allclose(ema_w.ema_model.fc.weight, torch.full((4, 4), 5.5), atol=1e-6), "Warmup step 1 math wrong"
    ema_w.update(model_w)
    assert torch.allclose(ema_w.ema_model.fc.weight, torch.full((4, 4), 5.95), atol=1e-6), "Warmup step 2 math wrong"

    # 4. Checkpoint Round-Trip
    ckpt = ema.state_dict()
    restored = EMA(TinyNet(0.0), decay=0.5, warmup_steps=99)
    restored.load_state_dict(ckpt)
    assert torch.allclose(restored.ema_model.fc.weight, torch.full((4, 4), 1.19), atol=1e-6), "Restored weights mismatch"
    assert restored.num_updates == 2 and restored.decay == 0.9 and restored.warmup_steps == 0, "Restored metadata mismatch"

    print("Brick 3 (EMA & Checkpointing) passed!")'''
