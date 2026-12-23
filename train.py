import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import copy
import argparse
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
import os
import random
import numpy as np
from src.models.dit import dit
from src.objectives.ddpm import DDPM
from src.objectives.flow_matching import flowmatching
from src.utils.ema import EMA
import csv
import time
from torchvision.utils import save_image

def infinite_loader(loader:DataLoader):
    while True:
        yield from loader

def cifar_loader(data_dir:str,batch_size:int,num_workers:int,device:torch.device,overfit_batch:bool=False):
    transform_list=[]

    if not overfit_batch:
        transform_list.append(transforms.RandomHorizontalFlip())
    transform_list.extend([transforms.ToTensor(),transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])
    
    dataset=datasets.CIFAR10(root=data_dir,train=True,download=True,transform=transforms.Compose(transform_list))
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=not overfit_batch,num_workers=num_workers,drop_last=True,pin_memory=(device.type=="cuda"))
    return infinite_loader(loader)

def parse_args():
    parser=argparse.ArgumentParser(description="train ddpm or flow matching model")
    #core
    parser.add_argument("--objective",type=str,default="ddpm",choices=["ddpm","flow_matching"],help="training objective:'ddpm' or 'flow_matching'")
    parser.add_argument("--data_dir",type=str,default="./data",help="path to dataset directory")
    parser.add_argument("--output_dir",type=str,default="./runs",help="directory for checkpoints and samples")
    parser.add_argument("--seed",type=int,default=42,help="random seed")

    #optimization
    parser.add_argument("--total_steps",type=int,default=100000,help="total training steps")
    parser.add_argument("--lr",type=float,default=1e-4,help="learning rate")
    parser.add_argument("--batch_size",type=int,default=128,help="batch size")
    parser.add_argument("--ema_decay",type=float,default=0.9999,help="ema decay rate")
    parser.add_argument("--ema_warmup",type=int,default=2000,help="ema warmup steps")
    parser.add_argument("--grad_clip",type=float,default=1.0,help="gradient clipping")
    parser.add_argument("--amp",action="store_true",help="Enable automatic mixed precision (FP16/BF16)")
    parser.add_argument("--num_workers",type=int,default=2,help="dataloader work processes")

    #logging and kaggle resuming
    parser.add_argument("--log_every",type=int,default=100,help="log metrices every n steps")
    parser.add_argument("--sample_every",type=int,default=5000,help="generate sample every n steps")
    parser.add_argument("--save_every",type=int,default=5000,help="save checkpoint every n steps")
    parser.add_argument("--resume",type=str,default=None,help="Path to checkpoint to resume training from")

    #debugging
    parser.add_argument("--overfit_batch",action="store_true",help="Lock onto a single batch for fast local sanity checks")

    return parser.parse_args()

def seed_everything(seed:int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoints(ckpt_path:str,step:int,model:nn.Module,ema,optimizer:torch.optim.Optimizer,scaler:torch.amp.GradScaler,fixed_x0:torch.Tensor,fixed_y:torch.Tensor,args):
    os.makedirs(os.path.dirname(ckpt_path),exist_ok=True)
    tmp_path=f"{ckpt_path}.tmp"
    ckpt={
        "step":step,
        "model":model.state_dict(),
        "ema":ema.state_dict(),
        "optimizer":optimizer.state_dict(),
        "scaler":scaler.state_dict(),
        "fixed_x0":fixed_x0,
        "fixed_y":fixed_y,
        "args":vars(args)
    }
    torch.save(ckpt,tmp_path)
    os.replace(tmp_path,ckpt_path)

def setup_training(args):
    seed_everything(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp=args.amp and device.type=="cuda"
    model=dit().to(device)
    if args.objective == "ddpm":
        objective = DDPM().to(device)
    elif args.objective == "flow_matching":
        objective = flowmatching().to(device)
    else:
        raise ValueError(f"Unknown objective: {args.objective}")
    ema=EMA(model,decay=args.ema_decay,warmup_steps=args.ema_warmup)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.0)
    scaler=torch.amp.GradScaler("cuda",enabled=use_amp)

    #pre generated fixed noise and labels
    fixed_y=torch.arange(10,device=device).repeat(4)
    fixed_x0=torch.randn(40,3,32,32,device=device)
    run_dir=os.path.join(args.output_dir,args.objective)
    os.makedirs(run_dir,exist_ok=True)
    ckpt_path=os.path.join(run_dir,"latest.pt")

    start_step=0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        fixed_x0 = ckpt["fixed_x0"].to(device)
        fixed_y = ckpt["fixed_y"].to(device)
        start_step = ckpt["step"]
        print(f"Resumed from {args.resume} at step {start_step}")
    return {
        "device": device,
        "use_amp": use_amp,
        "model": model,
        "objective": objective,
        "ema": ema,
        "optimizer": optimizer,
        "scaler": scaler,
        "fixed_x0": fixed_x0,
        "fixed_y": fixed_y,
        "run_dir": run_dir,
        "ckpt_path": ckpt_path,
        "start_step": start_step,
    }

#training

def training_loops(state:dict,data_iter,args):  
    device=state["device"]
    use_amp=state["use_amp"]
    model=state["model"]
    objective=state["objective"]
    ema=state["ema"]
    optimizer=state["optimizer"]
    scaler=state["scaler"]
    fixed_x0=state["fixed_x0"]
    fixed_y=state["fixed_y"]
    run_dir=state["run_dir"]
    ckpt_path=state["ckpt_path"]
    start_step=state["start_step"]

    samples_dir=os.path.join(run_dir,"samples")
    os.makedirs(samples_dir,exist_ok=True)
    metrics_path=os.path.join(run_dir,"metrics.csv")

    #initializing csv header if starting fresh
    if start_step == 0 and not os.path.exists(metrics_path):
        with open(metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss"])
    if args.overfit_batch:
        fixed_batch=next(data_iter)
    model.train()
    t_log=time.time()
    steps_since_log=0

    for step in range(start_step+1,args.total_steps+1):
        x,y=fixed_batch if args.overfit_batch else next(data_iter)
        x=x.to(device,non_blocking=True)
        y=y.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):#automatic mixed precision
            loss=objective.training_loss(model,x,y)

        scaler.scale(loss).backward()#it scales the loss by multiplying with a large scale factor so tiny gradients cannot underflow to 0
        scaler.unscale_(optimizer)#after gradient calculation nullifies the above step
        torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
        scaler.step(optimizer)#used so if scale factor was too large and gradient reached to inf or NaN then scale factor is decreased and that itertaion is skipped
        scaler.update()#adjusts scale factor for next iteration
        ema.update(model)
        steps_since_log+=1

        #logging
        if step%args.log_every==0:
            elapsed=time.time()-t_log
            steps_per_sec=steps_since_log/max(elapsed,1e-6)
            loss_val=loss.item()
            print(
                f"[{args.objective}] Step {step}/{args.total_steps} | "
                f"Loss: {loss_val:.4f} | {steps_per_sec:.2f} steps/s"
            )
            with open(metrics_path,"a",newline="") as f:
                writer=csv.writer(f)
                writer.writerow([step,f"{loss_val:.6f}"])
            t_log=time.time()
            steps_since_log=0

        #sampling
        if step%args.sample_every==0:
            ema.ema_model.eval()
            with torch.no_grad():
                if args.objective=="flow_matching":
                    samples=objective.sample(ema.ema_model,shape=fixed_x0.shape,y=fixed_y,cfg_scale=2.0)
                elif args.objective=="ddpm" or args.objective==None:#as default objective is ddpm
                    samples=objective.sample(ema.ema_model,batch_size=fixed_y.shape[0],y=fixed_y,cfg_scale=2.0,)
                else:
                    print("give proper value of objective")
                    return
                samples=samples.clamp(-1.0,1.0)
                save_path=os.path.join(samples_dir,f"step_{step:06d}.png")
                save_image(samples,save_path,nrow=10,value_range=(-1,1),normalize=True)#built in function already imported
        
        #checkpointing
        if step%args.save_every==0:
            save_checkpoints(ckpt_path=ckpt_path,step=step,model=model,ema=ema,optimizer=optimizer,scaler=scaler,fixed_x0=fixed_x0,fixed_y=fixed_y,args=args)

def main():
    args = parse_args()
    state = setup_training(args)
    data_iter = cifar_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=state["device"],
        overfit_batch=args.overfit_batch,
    )
    training_loops(state, data_iter, args)

if __name__ == "__main__":
    main()
