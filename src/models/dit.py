import torch
import torch.nn as nn
import math

class PatchEmbed(nn.Module):
    def __init__(self,img_size:int=32,patch_size:int=2,in_chans:int=3,embed_dim:int=384):
        super().__init__()
        self.num_patches=(img_size//patch_size)**2
        self.proj=nn.Conv2d(in_chans,embed_dim,kernel_size=patch_size,stride=patch_size)

    def forward(self,x:torch.Tensor):#x:(B,C,H,W)
        x=self.proj(x)#X:(B,embed_dim,H//p,W//p)
        x=x.flatten(2)#flatten takes start dim, end dim as inputs X:(B,embed_dim,N)
        x=x.transpose(1,2)#X:(B,N,embed_dim)
        return x

'''if __name__ == "__main__":
    patch_embed = PatchEmbed(img_size=14, patch_size=2, in_chans=3, embed_dim=17)
    x = torch.randn(2, 3, 14, 14)
    out = patch_embed(x)
    assert out.shape == (2, 49, 17), f"Expected (2, 49, 17), got {out.shape}"
    print("Brick 1 (PatchEmbed) passed:", out.shape)'''

class time_embedder(nn.Module):
    def __init__(self,hidden_size:int,freq_embed_size:int=256):
        super().__init__()
        self.freq_embed_size=freq_embed_size#we take freq_embed_size because its more than enough to make different positional encodings for out data and then we turn it into our required dimension using linear transformation and we want that there is good level of gap in encodings so its better if angles are quite at distnace
        self.mlp=nn.Sequential(
            nn.Linear(freq_embed_size,hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size,hidden_size),
        )

    @staticmethod
    def time_embedding(t:torch.Tensor,dim:int,max_period:int=1000):#we use same w vector for each time step and each time step is represented using 256 dimensions so most of dimensions still remain same for all time steps even if some dimensions collide
        half=dim//2#we take half of dimensions as we calculate sin and cos both for angles so we get required number of angles
        freqs=torch.exp(-math.log(max_period)*torch.arange(0,half,dtype=torch.float32,device=t.device)/half)
        args=t[:,None].float()*freqs[None]#using this None keyword makes it a 2D vector from 1D and * works here differently read it once
        embeddings=torch.cat([torch.cos(args),torch.sin(args)],dim=-1)
        if dim%2==1:
            embeddings=torch.cat([embeddings,torch.zeros_like(embeddings[:,:1])],dim=-1)#number of rows to be same and only 1 column
        return embeddings

    def forward(self,t:torch.Tensor):
        t_freq=self.time_embedding(t,self.freq_embed_size)
        t_emb=self.mlp(t_freq)
        return t_emb

class lable_embedder(nn.Module):
    def __init__(self,num_class:int,hidden_size:int,dropout_prob:float):
        super().__init__()
        use_cfg_embedding=(dropout_prob>0)#we check if we use dropuout and if yes we add another calss hence giving 1 if yes else 0 and is added in number of rows below
        self.embedding_table=nn.Embedding(num_class+use_cfg_embedding,hidden_size)#column in this table contain scores for different attributes for different class in a sense
        self.num_class=num_class
        self.dropout_prob=dropout_prob

    def token_drop(self,labels:torch.Tensor,force_drop_ids:torch.Tensor=None):
        if force_drop_ids is None:#its not explicitly mentioned that which ids are to be dropped
            drop_ids=torch.randn(labels.shape[0],device=labels.device)<self.dropout_prob#drop ids with rand values <dropout prob
        else:#if its explicity mentioned
            drop_ids=(force_drop_ids==1)
        labels=torch.where(drop_ids,self.num_class,labels)#replaces wherever drop id is true to num_class i.e. 10 here
        return labels

    def forward(self,labels:torch.Tensor,train:bool,force_drop_ids:torch.Tensor=None):
        use_dropout=self.dropout_prob>0
        if(train and use_dropout) or (force_drop_ids is not None):
            labels=self.token_drop(labels,force_drop_ids)
        embeddings=self.embedding_table(labels)
        return embeddings

'''if __name__ == "__main__":
    B, D = 5, 17
    t_embedder = time_embedder(hidden_size=D, freq_embed_size=16)
    y_embedder = lable_embedder(num_class=10, hidden_size=D, dropout_prob=0.1)

    t = torch.randint(0, 1000, (B,))
    y = torch.randint(0, 10, (B,))

    t_emb = t_embedder(t)
    # Force-drop index 0 and 2 to verify they map to null class 10
    y_emb = y_embedder(y, train=False, force_drop_ids=torch.tensor([1, 0, 1, 0, 0]))

    assert t_emb.shape == (B, D), f"Expected {(B, D)}, got {t_emb.shape}"
    assert y_emb.shape == (B, D), f"Expected {(B, D)}, got {y_emb.shape}"
    assert torch.allclose(y_emb[0], y_embedder.embedding_table.weight[10]), "Null class mapping failed!"
    print("Brick 2 (TimestepEmbedder + LabelEmbedder) passed:", t_emb.shape, y_emb.shape)'''

class ditblock(nn.Module):
    def __init__(self,hidden_size:int=384,num_head:int=6,mlp_ratio:float=4.0):
        super().__init__()
        self.norm1=nn.LayerNorm(hidden_size,eps=1e-6,elementwise_affine=False)
        self.norm2=nn.LayerNorm(hidden_size,eps=1e-6,elementwise_affine=False)
        self.attn=nn.MultiheadAttention(embed_dim=hidden_size,num_heads=num_head,batch_first=True)
        self.mlp=nn.Sequential(
            nn.Linear(hidden_size,int(hidden_size*mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden_size*mlp_ratio),hidden_size)
        )
        self.adaLN_modulation=nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size,num_head*hidden_size,bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight,0)#initialises the weights of above linear layer to 0
        nn.init.constant_(self.adaLN_modulation[-1].bias,0)

    def forward(self,x:torch.Tensor,c:torch.Tensor):
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=(self.adaLN_modulation(c)).unsqueeze(1).chunk(6,dim=-1)#we obtain a (b,6*d) tensor and break it into 6 tensors of (b,1,d)
        qkv=self.norm1(x)*(1+scale_msa)+shift_msa#we pass this into attention as all three query,key and value
        attn_out=self.attn(qkv,qkv,qkv,need_weights=False)[0]#we get answer to attn_out as attn_out,None if need_Weights is false and attn_out,weights if its true so we use [0] to extract only out
        x=x+attn_out*gate_msa
        mlp_out=(1+scale_mlp)*self.norm2(x)+shift_mlp
        x=x+mlp_out*gate_mlp
        return x

'''if __name__=="__main__":
    torch.manual_seed(42)
    B, N, D = 3, 17, 384#Prime batch & token counts to catch silent axis swaps
    block = ditblock(hidden_size=D, num_head=6, mlp_ratio=4.0)

    x = torch.randn(B, N, D, requires_grad=True)
    c = torch.randn(B, D)

    # 1. Shape & Identity Initialization Check (adaLN-Zero)
    out = block(x, c)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"
    assert torch.allclose(out, x, atol=1e-6), "adaLN-Zero failed: block is not an identity map at init!"

    # 2. Gradient Flow Check (gates are 0, so dL/d(gate) = branch_out != 0)
    loss = out.pow(2).mean()
    loss.backward()
    mod_linear = block.adaLN_modulation[-1]
    assert mod_linear.weight.grad is not None and mod_linear.weight.grad.abs().sum() > 0, (
        "Dead graph: gradients did not reach adaLN_modulation!"
    )
    assert x.grad is not None, "Gradients did not flow back to input tokens x!"

    # 3. Active Conditioning Check (non-zero modulation must alter tokens)
    with torch.no_grad():
        mod_linear.bias.fill_(0.1)
        out_perturbed = block(x.detach(), c)
    assert not torch.allclose(out_perturbed, x.detach(), atol=1e-4), (
        "Block ignored conditioning c even after non-zero modulation!"
    )

    print(f"Brick 3 (ditBlock) passed: {out.shape} | identity_init=True | grads_flowing=True")
'''
class Final_Layer(nn.Module):
    def __init__(self,hidden_size:int,patch_size:int=2,out_channels:int=3):
        super().__init__()
        self.adaLN_modulation=nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size,2*hidden_size,bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight,0)
        nn.init.constant_(self.adaLN_modulation[-1].bias,0)
        self.norm_final=nn.LayerNorm(hidden_size,elementwise_affine=False,eps=1e-6)#to normalize x before modulating
        self.linear=nn.Linear(hidden_size,patch_size*patch_size*out_channels,bias=True)#to project into patch values
        nn.init.constant_(self.linear.weight,0)
        nn.init.constant_(self.linear.bias,0)

    def forward(self,x:torch.Tensor,c:torch.Tensor):
        shift,scale=(self.adaLN_modulation(c)).unsqueeze(1).chunk(2,dim=-1)
        x=self.norm_final(x)*(1+scale)+shift
        out=self.linear(x)
        return out

'''if __name__ == "__main__":
    torch.manual_seed(42)

    B, N, D = 3, 17, 384
    patch_size, out_channels = 2, 3
    expected_out_dim = patch_size * patch_size * out_channels  # 12

    final_layer = Final_Layer(
        hidden_size=D,
        patch_size=patch_size,
        out_channels=out_channels,
    )

    x = torch.randn(B, N, D, requires_grad=True)
    c = torch.randn(B, D)

    # 1. Shape & Zero-Initialization Check
    out = final_layer(x, c)
    assert out.shape == (B, N, expected_out_dim), (
        f"Expected {(B, N, expected_out_dim)}, got {out.shape}"
    )
    assert torch.all(out == 0), (
        "Zero-init failed: FinalLayer output is not all zeros at init!"
    )

    # 2. Gradient Flow Check (MSE against a non-zero target, matching real DDPM/OT-FM loss)
    target = torch.randn_like(out)
    loss = (out - target).pow(2).mean()
    loss.backward()
    assert (
        final_layer.linear.weight.grad is not None
        and final_layer.linear.weight.grad.abs().sum() > 0
    ), "Dead graph: gradients did not reach final_layer.linear!"

    # 3. Active Conditioning Check (once weights are non-zero, c must alter output)
    with torch.no_grad():
        final_layer.linear.weight.fill_(0.05)
        final_layer.adaLN_modulation[-1].weight.fill_(0.1)
        out_c1 = final_layer(x.detach(), c)
        out_c2 = final_layer(x.detach(), c + 1.0)
    assert not torch.allclose(out_c1, out_c2, atol=1e-4), (
        "FinalLayer ignored conditioning c!"
    )

    print(
        f"Brick 4 (FinalLayer) passed: {out.shape} | zero_init=True | grads_flowing=True"
    )
'''

#helper functions for dit class

def one_d_pos_embed(embed_dim:int,pos:torch.Tensor):
    freq=torch.arange(embed_dim/2,dtype=torch.float32)#assuming embed_dim is even
    freq=freq/(embed_dim/2.0)
    freq=1.0/(1000**freq)
    pos=pos.reshape(-1)
    out=torch.outer(pos,freq)#outer product
    return torch.cat([torch.sin(out),torch.cos(out)],dim=1)

def two_d_pos_embed(embed_dim:int,grid_size:int):
    grid_h=torch.arange(grid_size,dtype=torch.float32)
    grid_w=torch.arange(grid_size,dtype=torch.float32)
    grid_h,grid_w=torch.meshgrid(grid_h,grid_w,indexing="ij")#means first input stays same for a row and second input stays same for a column
    emb_h=one_d_pos_embed(embed_dim/2,grid_h)
    emb_w=one_d_pos_embed(embed_dim/2,grid_w)
    pos_embed=torch.cat([emb_h,emb_w],dim=1)
    return pos_embed.unsqueeze(0)#unsqueezed so it can work for all B 

class dit(nn.Module):
    def __init__(self,img_size:int=32,patch_size:int=2,in_channels:int=3,hidden_size:int=384,depth:int=12,num_head:int=6,mlp_ratio:float=4.0,class_drop_prob:float=0.1,num_class:int=10):
        super().__init__()
        self.x_embedder=PatchEmbed(img_size=img_size,patch_size=patch_size,in_chans=in_channels,embed_dim=hidden_size)
        self.t_embedder=time_embedder(hidden_size=hidden_size,freq_embed_size=256)
        self.y_embedder=lable_embedder(num_class=num_class,hidden_size=hidden_size,dropout_prob=class_drop_prob)
        self.final_layer=Final_Layer(hidden_size=hidden_size)
        self.blocks=nn.ModuleList([#stores instances of ditblock
            ditblock(hidden_size=hidden_size,num_head=num_head,mlp_ratio=mlp_ratio)
            for _ in range(depth)#loop so that each layer gets its own weight
        ])
        grid_size=img_size//patch_size
        pos_embed=two_d_pos_embed(hidden_size,grid_size)
        self.register_buffer("pos_embed",pos_embed)
        self.patch_size=patch_size
        self.in_chans=in_channels

    def unpatchify(self,x:torch.Tensor):#x is B,256,12
        h=w=int(x.shape[1]**0.5)
        c=self.in_chans
        p=self.patch_size
        x=x.reshape(x.shape[0],h,w,p,p,c)
        #now we purmutate dimensions of x so that we can merge x back into a complete image
        x=x.permute(0,5,1,3,2,4)
        img=x.reshape(x.shape[0],c,h*p,w*p)#back into image
        return img

    def forward(self,x,t,y):
        x=self.x_embedder(x)+self.pos_embed
        c=self.t_embedder(t)+self.y_embedder(y,self.training)
        for block in self.blocks:
            x=block(x,c)
        x=self.final_layer(x,c)
        return self.unpatchify(x)

'''if __name__ == "__main__":
    torch.manual_seed(42)
    model = dit()  # DiT-S/2 defaults: img_size=32, patch_size=2, hidden_size=384, depth=12, num_heads=6

    B = 3
    x = torch.randn(B, 3, 32, 32)
    t_discrete = torch.randint(0, 1000, (B,))  # DDPM timestep format
    t_continuous = torch.rand(B)               # OT Flow Matching time format t in [0, 1]
    y = torch.randint(0, 10, (B,))

    # 1. End-to-End Shape & Zero-Initialization Check
    out = model(x, t_discrete, y)
    assert out.shape == (B, 3, 32, 32), f"Expected {(B, 3, 32, 32)}, got {out.shape}"
    assert torch.all(out == 0), "Zero-init failed: Full DiT output is not exact zeros at init!"

    # 2. Parameter Count & Frozen Buffer Check (~32.48M trainable params for DiT-S/2)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 32_000_000 < trainable_params < 33_000_000, f"Unexpected param count: {trainable_params:,}"
    assert not model.pos_embed.requires_grad, "pos_embed should be a frozen buffer, not trainable!"

    # 3. Three-Step adaLN-Zero Wake-Up & Gradient Flow Check
    # Step 0 wakes up final_layer.linear; Step 1 wakes up x_embedder & adaLN_modulation;
    # Step 2 sends gradients through adaLN_modulation into t_embedder & y_embedder.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    target = torch.randn_like(out)

    for step in range(3):
        optimizer.zero_grad()
        pred = out if step == 0 else model(x, t_discrete, y)
        loss = (pred - target).pow(2).mean()
        loss.backward()
        if step < 2:
            optimizer.step()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.x_embedder.parameters()), \
        "Dead graph: gradients did not reach x_embedder!"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.t_embedder.parameters()), \
        "Dead graph: gradients did not reach t_embedder!"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.y_embedder.parameters()), \
        "Dead graph: gradients did not reach y_embedder!"

    # 4. Eval Mode, Continuous Time (OT-FM), & CFG Null-Class (index 10) Check
    model.eval()
    with torch.no_grad():
        y_null = torch.full((B,), 10, dtype=torch.long)
        out_cfg = model(x, t_continuous, y_null)
        assert out_cfg.shape == (B, 3, 32, 32), f"CFG forward shape mismatch: {out_cfg.shape}"

    print(
        f"Full DiT-S/2 passed: {out.shape} | params={trainable_params:,} "
        f"| zero_init=True | end_to_end_grads=True | cfg_eval=True"
    )'''