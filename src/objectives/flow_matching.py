import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class flowmatching(nn.Module):
    def __init__(self,num_class:int=10,time_scale:float=1000.0):
        super().__init__()
        self.num_class=num_class
        self.time_scale=time_scale

    def interpolate(self,x_1,t,x_0=None):
        if x_0 is None:
            x_0=torch.randn_like(x_1)
        t_broadcast=t[:,None,None,None]
        x_t=(1-t_broadcast)*x_0+t_broadcast*x_1
        u_t=x_1-x_0
        return (x_t,u_t)

    def training_loss(self,model,x_1,y):
        t=torch.rand(size=(x_1.shape[0],),device=x_1.device,dtype=x_1.dtype)
        x_t,u_t=self.interpolate(x_1,t)
        v_pred=model(x_t,t*self.time_scale,y)
        return F.mse_loss(v_pred,u_t)

    def predict_velocity(self,model:nn.Module,x,t,y,cfg_scale:float=1.0):   
        if cfg_scale==1.0:
            return model(x,t*self.time_scale,y)
        y_null=torch.full_like(y,self.num_class)
        x_cat=torch.cat([x,x],dim=0)
        y_cat=torch.cat([y,y_null],dim=0)
        t_cat=torch.cat([t,t],dim=0)
        v_cond,v_uncond=model(x_cat,t_cat*self.time_scale,y_cat).chunk(2,dim=0)
        return v_uncond+cfg_scale*(v_cond-v_uncond)

    @torch.no_grad()
    def sample(self,model:nn.Module,shape,y,num_steps:int=50,cfg_scale:float=1.0,solver:str="euler",x_0=None):
        if solver not in ("euler","heun"):
            raise ValueError(f"invalid solver,expected euler or heun")
        if x_0 is not None:
            x=x_0.clone()
        else:
            x=torch.randn(shape,device=y.device)
        time_grid=torch.linspace(0.0,1.0,num_steps+1,device=x.device,dtype=x.dtype)
        for t_curr,t_next in zip(time_grid[:-1],time_grid[1:]):
            dt=t_next-t_curr
            t_curr_batch=torch.full((x.shape[0],),t_curr.item(),device=x.device,dtype=x.dtype)
            v_1=self.predict_velocity(model,x,t_curr_batch,y,cfg_scale=cfg_scale)
            if solver=="euler":
                x=x+dt*v_1
            elif solver=="heun":
                x_pred=x+dt*v_1
                t_next_batch=torch.full((x.shape[0],),t_next.item(),device=x.device,dtype=x.dtype)
                v_2=self.predict_velocity(model,x_pred,t_next_batch,y,cfg_scale=cfg_scale)
                x=x+dt*0.5*(v_1+v_2)
        return x

'''if __name__ == "__main__":
    import math

    torch.manual_seed(42)
    fm = flowmatching(num_class=10, time_scale=1000.0)

    # 1. Exact Analytical ODE Test: dx/dt = x + t, x(0) = 0 => x(1) = e - 2
    # Depends on both x and t, so it catches broken time_scale, wrong t_next,
    # or forgetting to evaluate v2 at x_pred inside Heun.
    class CoupledODEModel(nn.Module):
        def forward(self, x, t_scaled, y):
            assert t_scaled.ndim == 1 and t_scaled.shape[0] == x.shape[0], (
                f"Expected 1D t of shape (B,), got {t_scaled.shape}"
            )
            t = (t_scaled / 1000.0).view(-1, 1, 1, 1)
            return x + t

    ode_model = CoupledODEModel()
    x_init = torch.zeros(4, 3, 8, 8)
    x_init_ref = x_init.clone()
    y_dummy = torch.zeros(4, dtype=torch.long)
    exact_val = math.e - 2.0  # ~0.7182818

    x_euler = fm.sample(ode_model, x_init.shape, y_dummy, num_steps=10, cfg_scale=1.0, solver="euler", x_0=x_init)
    x_heun = fm.sample(ode_model, x_init.shape, y_dummy, num_steps=10, cfg_scale=1.0, solver="heun", x_0=x_init)

    assert torch.equal(x_init, x_init_ref), "sample() mutated caller-provided x_0 in place"

    err_euler = (x_euler - exact_val).abs().max().item()
    err_heun = (x_heun - exact_val).abs().max().item()
    assert 0.10 < err_euler < 0.15, f"Unexpected Euler error: {err_euler:.4f} (expected ~0.1245)"
    assert err_heun < 0.01, f"Heun error too large: {err_heun:.4f} (expected ~0.0042)"

    # 2. CFG Algebra & Batching Test: v_cond=3.0, v_uncond=1.0 => v_cfg = 1 + 2*w
    class CFGProbeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_batch_sizes = []

        def forward(self, x, t_scaled, y):
            self.seen_batch_sizes.append(x.shape[0])
            is_uncond = (y == 10).view(-1, 1, 1, 1)
            return torch.where(is_uncond, torch.ones_like(x), torch.full_like(x, 3.0))

    cfg_model = CFGProbeModel()
    x_zero = torch.zeros(4, 3, 8, 8)

    # cfg_scale == 1.0 should skip the unconditional pass (batch size stays B=4)
    out_w1 = fm.sample(cfg_model, x_zero.shape, y_dummy, num_steps=4, cfg_scale=1.0, solver="euler", x_0=x_zero)
    assert torch.allclose(out_w1, torch.full_like(x_zero, 3.0), atol=1e-5), "CFG w=1.0 failed"
    assert cfg_model.seen_batch_sizes == [4, 4, 4, 4], (
        f"cfg_scale=1.0 should run single B=4 passes, got {cfg_model.seen_batch_sizes}"
    )

    # cfg_scale != 1.0 should batch [cond, uncond] into 2*B=8
    cfg_model.seen_batch_sizes.clear()
    out_w25 = fm.sample(cfg_model, x_zero.shape, y_dummy, num_steps=4, cfg_scale=2.5, solver="euler", x_0=x_zero)
    assert torch.allclose(out_w25, torch.full_like(x_zero, 6.0), atol=1e-5), "CFG w=2.5 integration failed"
    assert cfg_model.seen_batch_sizes == [8, 8, 8, 8], (
        f"CFG should batch cond+uncond into 2*B=8 passes, got {cfg_model.seen_batch_sizes}"
    )

    out_w0 = fm.sample(cfg_model, x_zero.shape, y_dummy, num_steps=4, cfg_scale=0.0, solver="euler", x_0=x_zero)
    assert torch.allclose(out_w0, torch.full_like(x_zero, 1.0), atol=1e-5), "CFG w=0.0 integration failed"

    # 3. Invalid Solver Guard
    try:
        fm.sample(ode_model, (2, 3, 8, 8), torch.zeros(2, dtype=torch.long), solver="rk4")
        raise AssertionError("Expected ValueError for unsupported solver='rk4'")
    except ValueError:
        pass

    # 4. Contract Smoke Test (x_0=None, no_grad, null-class index, Euler & Heun)
    class TinyDiTContract(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, kernel_size=1)
            self.label_emb = nn.Embedding(num_classes + 1, 3)

        def forward(self, x, t_scaled, y):
            assert t_scaled.ndim == 1 and t_scaled.shape[0] == x.shape[0]
            assert y.ndim == 1 and y.shape[0] == x.shape[0]
            t_bias = (t_scaled / 1000.0).view(-1, 1, 1, 1) * 0.1
            y_bias = self.label_emb(y).view(-1, 3, 1, 1) * 0.1
            return self.conv(x) + t_bias + y_bias

    smoke_model = TinyDiTContract(num_classes=10).eval()
    y_test = torch.randint(0, 10, (4,))
    for solver_name in ("euler", "heun"):
        samples = fm.sample(smoke_model, (4, 3, 32, 32), y_test, num_steps=4, cfg_scale=2.0, solver=solver_name)
        assert samples.shape == (4, 3, 32, 32), f"{solver_name}: wrong sample shape"
        assert torch.isfinite(samples).all(), f"{solver_name}: NaN/Inf in samples"
        assert not samples.requires_grad, f"{solver_name}: sample() leaked autograd graph"

    print(f"Brick 2 (ODE Sampling & CFG) passed: euler_err={err_euler:.4f}, heun_err={err_heun:.4f}")'''
