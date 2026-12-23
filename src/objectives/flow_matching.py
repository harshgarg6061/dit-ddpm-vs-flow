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
