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
