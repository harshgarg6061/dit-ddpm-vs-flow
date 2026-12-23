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
