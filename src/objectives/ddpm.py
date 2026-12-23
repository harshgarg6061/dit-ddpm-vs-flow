import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class DDPM(nn.Module):
    def __init__(self,timestep:int=100,beta_start:float=1e-4,beta_end:float=0.02,num_class:int=10):
        super().__init__()
        self.timestep=timestep
        self.num_class=num_class
        betas=torch.linspace(beta_start,beta_end,timestep,dtype=torch.float32)
        alphas=1.0-betas
        alphas_cum=torch.cumprod(alphas,dim=0)
        alphas_cum_prev=F.pad(alphas_cum[:-1],(1,0),value=1.0)#as at t=0 we have zero noise so value at first index is 1.0
        sqrt_alphas_cum=torch.sqrt(alphas_cum)
        sqrt_one_alphas_cum=torch.sqrt(1.0-alphas_cum)
        sqrt_recip_alphas=torch.sqrt(1.0/alphas)
        posterior_var=betas*(1.0-alphas_cum_prev)/(1.0-alphas_cum)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas",alphas)
        self.register_buffer("alphas_cum",alphas_cum)
        self.register_buffer("alphas_cum_prev",alphas_cum_prev)
        self.register_buffer("sqrt_alphas_cum",sqrt_alphas_cum)
        self.register_buffer("sqrt_one_alphas_cum",sqrt_one_alphas_cum)
        self.register_buffer("sqrt_recip_alphas",sqrt_recip_alphas)
        self.register_buffer("posterior_var",posterior_var)

    def _extract(self,coeff,t,x_shape):#it looks up each image's scalar coeff and reshapes it so it can be prodcasted across B,C,H,W
        out=coeff.gather(-1,t)
        out=out.reshape(t.shape[0],*((1,)*(len(x_shape)-1)))
        return out

    def q_sample(self,x_start:torch.Tensor,t:torch.Tensor,noise:torch.Tensor=None):
        if noise is None:
            noise=torch.randn_like(x_start)
        sqrt_alphas_cum_t=self._extract(self.sqrt_alphas_cum,t,x_start.shape)
        sqrt_alphas_one_cum_t=self._extract(self.sqrt_one_alphas_cum,t,x_start.shape)
        x_t=sqrt_alphas_cum_t*x_start+sqrt_alphas_one_cum_t*noise
        return (x_t,noise)

    def training_loss(self,model:nn.Module,x_start,y):#here we pass dit as our model
        B=x_start.shape[0]
        device=x_start.device
        t=torch.randint(0,self.timestep,(B,),device=device,dtype=torch.long)
        x_t,noise=self.q_sample(x_start,t)
        pred_noise=model(x_t,t,y)
        return F.mse_loss(pred_noise,noise)

    @torch.no_grad()
    def sample(self,model:nn.Module,batch_size,y,cfg_scale:float=1.5,img_size:int=32,channel:int=3):
        device=self.betas.device
        y=y.to(device)
        x=torch.randn((batch_size,channel,img_size,img_size),device=device)
        for i in reversed(range(self.timestep)):
            t=torch.full((batch_size,),i,device=device,dtype=torch.long)
            if cfg_scale==1.0:
                eps=model(x,t,y)
            if cfg_scale>1.0:
                y_null=torch.full_like(y,self.num_class)
                x_in=torch.cat([x,x],dim=0)
                t_in=torch.cat([t,t],dim=0)
                y_in=torch.cat([y,y_null],dim=0)
                eps_cond,eps_uncond=model(x_in,t_in,y_in).chunk(2,dim=0)
                eps=eps_uncond+cfg_scale*(eps_cond-eps_uncond)
            betas_t=self._extract(self.betas,t,x.shape)
            sqrt_one_alphas_cum_t=self._extract(self.sqrt_one_alphas_cum,t,x.shape)
            sqrt_recip_alphas_t=self._extract(self.sqrt_recip_alphas,t,x.shape)
            mean=sqrt_recip_alphas_t*(x-(betas_t/sqrt_one_alphas_cum_t)*eps)
            if i > 0:
                posterior_var_t=self._extract(self.posterior_var,t,x.shape)
                z=torch.randn_like(x)
                x=mean+torch.sqrt(posterior_var_t)*z
            else:
                x=mean
        return x.clamp(-1.0,1.0)

'''if __name__ == "__main__":
    torch.manual_seed(42)
    ddpm = ddpm(timestep=1000)

    # 1. Zero trainable params & proper buffer registration
    trainable_params = sum(p.numel() for p in ddpm.parameters() if p.requires_grad)
    assert trainable_params == 0, f"DDPM should have 0 trainable params, got {trainable_params}"
    buffers = dict(ddpm.named_buffers())
    expected_buffers = {
        "betas", "alphas", "alphas_cum", "alphas_cum_prev",
        "sqrt_alphas_cum", "sqrt_one_alphas_cum",
        "sqrt_recip_alphas", "posterior_var",
    }
    assert expected_buffers.issubset(buffers.keys()), f"Missing buffers: {expected_buffers - set(buffers.keys())}"

    # 2. Schedule boundary physics (t=0 preserves signal, t=999 destroys signal)
    assert ddpm.alphas_cum[0] > 0.999, f"Expected alpha_bar[0] ~ 0.9999, got {ddpm.alphas_cum[0]:.6f}"
    assert ddpm.alphas_cum[-1] < 1e-4, f"Expected alpha_bar[999] < 1e-4, got {ddpm.alphas_cum[-1]:.6f}"
    assert torch.isclose(ddpm.posterior_var[0], torch.tensor(0.0)), 
        f"Expected posterior_variance[0] == 0, got {ddpm.posterior_var[0]}"

    # 3. _extract shape & value alignment check
    B = 4
    t = torch.tensor([0, 10, 500, 999], dtype=torch.long)
    extracted = ddpm._extract(ddpm.sqrt_alphas_cum, t, (B, 3, 32, 32))
    assert extracted.shape == (B, 1, 1, 1), f"Expected {(B, 1, 1, 1)}, got {extracted.shape}"
    assert torch.allclose(extracted.squeeze(), ddpm.sqrt_alphas_cum[t]), "_extract values do not match!"

    print(
        f"Brick 1 (DDPM Schedule) passed: alpha_bar[0]={ddpm.alphas_cum[0]:.4f} "
        f"| alpha_bar[999]={ddpm.alphas_cum[-1]:.6f} | extract_shape={extracted.shape}"
    )'''
'''if __name__ == "__main__":
    from src.models.dit import dit

    torch.manual_seed(42)
    ddpm = ddpm(timestep=1000)

    # 1. Forward Diffusion (q_sample) Boundary Physics
    B = 8
    x0 = torch.ones(B, 3, 32, 32)  # constant +1 image
    x_t0, _ = ddpm.q_sample(x0, torch.zeros(B, dtype=torch.long))
    x_t999, _ = ddpm.q_sample(x0, torch.full((B,), 999, dtype=torch.long))

    assert torch.allclose(x_t0, x0, atol=0.05), "At t=0, x_t should closely match x0!"
    assert x_t999.mean().abs() < 0.15 and 0.85 < x_t999.std() < 1.15, (
        f"At t=999, x_t should be ~N(0,1), got mean={x_t999.mean():.3f}, std={x_t999.std():.3f}"
    )

    # 2. Explicit Noise Consistency Check
    fixed_noise = torch.randn_like(x0)
    t_mid = torch.full((B,), 500, dtype=torch.long)
    x_t500, returned_noise = ddpm.q_sample(x0, t_mid, noise=fixed_noise)
    assert torch.equal(returned_noise, fixed_noise), "q_sample must return the exact noise tensor used!"
    assert x_t500.shape == x0.shape, f"Expected {x0.shape}, got {x_t500.shape}"

    # 3. Training Loss & Zero-Init Baseline (~1.0 MSE) + Backprop into DiT-S/2
    model = dit()
    y = torch.randint(0, 10, (B,))
    loss = ddpm.training_loss(model, x0, y)

    assert loss.ndim == 0, f"Expected scalar loss, got shape {loss.shape}"
    assert 0.85 < loss.item() < 1.15, (
        f"With zero-init DiT, step-0 MSE against N(0,1) noise should be ~1.0, got {loss.item():.4f}"
    )

    loss.backward()
    assert model.final_layer.linear.weight.grad.abs().sum() > 0, "Loss did not backprop into DiT!"

    print(
        f"Brick 2 (DDPM Forward & Loss) passed: step0_loss={loss.item():.4f} "
        f"| t999_mean={x_t999.mean():.3f} | t999_std={x_t999.std():.3f}"
    )'''
'''if __name__ == "__main__":
    from src.models.dit import dit

    torch.manual_seed(42)
    model = dit()
    ddpm = DDPM(timestep=1000)

    # 1. Training Loss Check
    B = 4
    x0 = torch.randn(B, 3, 32, 32).clamp(-1.0, 1.0)
    y = torch.randint(0, 10, (B,))
    loss = ddpm.training_loss(model, x0, y)
    assert loss.ndim == 0 and 0.85 < loss.item() < 1.15, f"Unexpected step-0 loss: {loss.item():.4f}"

    # 2. Reverse Sampling Check (Standard & CFG with 5 steps for fast CPU check)
    fast_ddpm = DDPM(timestep=5)
    model.eval()
    y_sample = torch.tensor([0, 7], dtype=torch.long)  # e.g., airplane & horse

    samples_no_cfg = fast_ddpm.sample(model, batch_size=2, y=y_sample, cfg_scale=1.0)
    samples_cfg = fast_ddpm.sample(model, batch_size=2, y=y_sample, cfg_scale=1.5)

    for name, s in [("no_cfg", samples_no_cfg), ("cfg", samples_cfg)]:
        assert s.shape == (2, 3, 32, 32), f"{name}: expected (2, 3, 32, 32), got {s.shape}"
        assert torch.isfinite(s).all(), f"{name}: found NaN or Inf in generated samples!"
        assert s.min() >= -1.0 and s.max() <= 1.0, f"{name}: samples out of [-1, 1] bounds!"
        assert not s.requires_grad, f"{name}: sample() should run under @torch.no_grad()!"

    print(
        f"Full DDPM Engine passed: loss={loss.item():.4f} | no_cfg={samples_no_cfg.shape} "
        f"| cfg={samples_cfg.shape} | range=[{samples_cfg.min():.2f}, {samples_cfg.max():.2f}]"
    )'''

