"""Dense-tagged vs hard-masked raw bipartite routing, compact STRM/EBR adaptations."""
from pathlib import Path
import math
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'experiments/E07/sweep'))
import study
from ebrbench import models,tasks,vendor

WIDTH=32
HEADS=2
TRAIN_STEPS={'strm':8,'ebr':6}
GRADED={'strm':4,'ebr':3}


def require(ok,text):
    if not ok:
        raise ValueError(text)


def routing_rms(x,epsilon=1e-5):
    # Keep double for finite differences; real fits are float32, algebra identical to upstream.
    y=x if x.dtype in (torch.float32,torch.float64) else x.float()
    return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+epsilon)).to(x.dtype)


def graph_tensors(data,split):
    A=torch.from_numpy(data['A'][:,:6].copy()).float()
    B=torch.from_numpy(data['b'][:,:6].copy()).float()
    H=torch.from_numpy(data['known']).long()
    require(A.shape[1:]==(6,16) and bool((A.sum(-1)==3).all()) and
            bool(torch.isin(H, torch.tensor([-1,0,1])).all()), 'not the pinned 16×6 input')
    onehot=F.one_hot(H+1,3).float()
    features=torch.cat((onehot,A.transpose(1,2),B[:,None,:].expand(-1,16,-1)),dim=-1)
    return tasks.Inputs('xor',split,features,H)


def unpack(x):
    # Raw edge and RHS bits passed through the original energy wrapper's static embed scale.
    return x[...,:3],(x[...,3:9]>.5).transpose(1,2),x[:,0,9:15]


class Routing(nn.Module):
    """Same padded operators in both arms; membership available as an edge tag in both."""
    def __init__(self,width=WIDTH,heads=HEADS):
        super().__init__()
        self.h=heads
        self.d=width//heads
        self.q=nn.Linear(width,width,bias=False)
        self.k=nn.Linear(width,width,bias=False)
        self.v=nn.Linear(width,width,bias=False)
        self.o=nn.Linear(width,width,bias=False)
        self.tag=nn.Parameter(torch.full((heads,),.5))
        self.mix=nn.Parameter(torch.full((heads,),.25))

    def forward(self,dst,src,edge,hard,return_weights=False,allow_override=None):
        B,L,_=dst.shape
        M=src.shape[1]
        q=self.q(dst).view(B,L,self.h,self.d).transpose(1,2)
        k=self.k(src).view(B,M,self.h,self.d).transpose(1,2)
        v=self.v(src).view(B,M,self.h,self.d).transpose(1,2)
        logit=q@k.transpose(-1,-2)/math.sqrt(self.d)
        tag=edge[:,None].to(dtype=q.dtype)
        logit=logit+self.tag[None,:,None,None]*tag
        allowed=(edge|(~torch.tensor(hard,dtype=torch.bool,device=edge.device)))
        if allow_override is not None:
            require(allow_override.shape==allowed.shape and allow_override.dtype==torch.bool,'illegal audit mask')
            allowed=allow_override
        allowed=allowed[:,None]
        # All-false reverse row is possible for a known variable absent from the clauses.
        weight=torch.softmax(logit.masked_fill(~allowed,-1e30),dim=-1)*allowed.to(q.dtype)
        weighted=(weight*(1+self.mix[None,:,None,None]*tag))@v
        out=self.o(weighted.transpose(1,2).reshape(B,L,self.h*self.d))
        return (out,weight) if return_weights else out


class ChainGraph(nn.Module):
    def __init__(self,width=WIDTH):
        super().__init__()
        self.v_to_f=Routing(width)
        self.f_to_v=Routing(width)
        self.fm=nn.Sequential(nn.Linear(width,width*2,bias=False),nn.SiLU(),
                              nn.Linear(width*2,width,bias=False))
        self.vm=nn.Sequential(nn.Linear(width,width*2,bias=False),nn.SiLU(),
                              nn.Linear(width*2,width,bias=False))

    def forward(self,v,f,A,hard,override=None):
        # Override is only used in the fixed-weight audit; the original edge tag is untouched.
        up,down=(None,None) if override is None else override
        movef=self.v_to_f(f,v,A,hard,allow_override=up)
        f=routing_rms(f+movef)
        f=routing_rms(f+self.fm(f))
        movev=self.f_to_v(v,f,A.transpose(1,2),hard,allow_override=down)
        v=routing_rms(v+movev)
        v=routing_rms(v+self.vm(v))
        return v,f


class GraphStrm(nn.Module):
    def __init__(self,hard,width=WIDTH):
        super().__init__()
        self.hard=hard
        self.width=width
        self.pins=nn.Linear(3,width,bias=False)
        self.rhs=nn.Linear(2,width,bias=False)
        self.block=ChainGraph(width)
        self.register_buffer('start',torch.randn(width))
        self.register_buffer('rates',torch.logspace(0,-math.log10(49),width))
        self.read=nn.Linear(width//2,2,bias=False)
        self.halt=nn.Linear(width//2,1)

    def forward(self,batch,steps):
        x=batch.inputs.features[batch.ix]
        pins,A,rhs=unpack(x)
        p0=self.pins(pins)
        f0=self.rhs(torch.stack((1-rhs,rhs),-1))
        z=self.start.expand_as(p0)
        rates=self.rates[None,None]
        if self.training:
            rates=rates.pow(1.5**torch.empty(len(z),1,1,device=z.device).uniform_(-1,1))
        for t in range(steps):
            with torch.set_grad_enabled(self.training and t>=steps-GRADED['strm']):
                zz,_=self.block(vendor.rms_norm(z,1e-5)+p0,f0,A,self.hard)
                z=z+rates*(zz-z)
        last=vendor.rms_norm(z[...,self.width//2:],1e-5)
        return self.read(last),self.halt(last.mean(1)).flatten()

    def loss(self,batch,y):
        logits,halt=self(batch,TRAIN_STEPS['strm'])
        m=batch.pins<0
        correct=((logits.argmax(-1)==y)|~m).all(1).float()
        ce=vendor.stablemax_cross_entropy(logits,y,m)
        return ce.sum()/m.sum()+.25*F.binary_cross_entropy_with_logits(halt,correct)


class RawRows(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.scale=scale
        self._bound=None

    def bind(self,batch):
        if self._bound is not batch.inputs:
            self._bound=batch.inputs
            self.flat=batch.inputs.features.flatten(0,1)
        return (batch.ix[:,None]*16+torch.arange(16)[None]).long()

    def forward(self,ids):
        return self.flat[ids.long()]/self.scale


class GraphEnergy(nn.Module):
    def __init__(self,hard,width=WIDTH):
        super().__init__()
        self.hard=hard
        self.pins=nn.Linear(3,width,bias=False)
        self.rhs=nn.Linear(2,width,bias=False)
        self.block=ChainGraph(width)
        self.n_head=nn.Linear(width,1,bias=False)
        self.f_head=nn.Linear(width,1,bias=False)

    def forward(self,z,x,cos_sin):
        pins,A,rhs=unpack(x)
        p0=self.pins(pins)
        f0=self.rhs(torch.stack((1-rhs,rhs),-1))
        v,f=self.block(z+p0,f0,A,self.hard)
        return self.n_head(v).squeeze(-1).mean(-1)+self.f_head(f).squeeze(-1).mean(-1)


def ebr_opts(alpha):
    return dict(cycles=TRAIN_STEPS['ebr'],grad_cycles=GRADED['ebr'],
           randomize_min_cycles=TRAIN_STEPS['ebr'],reset_cycles_low=TRAIN_STEPS['ebr'],
           reset_cycles_high=TRAIN_STEPS['ebr'],step_size=float(alpha),
           step_size_low=alpha*2/3,step_size_high=alpha*7/6,noise_scale=.02,explore_k=2)


def build(method,hard,alpha):
    if method=='strm':
        return GraphStrm(hard)
    require(method=='ebr','unknown graph method')
    recipe=models.Recipe('xor','ebr','compact')
    cfg=vendor.config('xor','ebr','compact')
    cfg.update(ebr_opts(alpha))
    with patch.object(vendor,'config',return_value=cfg):
        net=models.build(recipe)
    inner=net.head.model.inner
    inner.embed_tokens=RawRows(inner.embed_scale)
    inner.level.energy=GraphEnergy(hard)
    require(net.segments==1 and net.cycles==TRAIN_STEPS['ebr'] and net.width==WIDTH and
            net.head.model.inner.config.grad_cycles==GRADED['ebr'] and
            net.head.model.inner.config.explore_k==2,'mismatched exact EBR settings')
    return net


def inverse_permuted_inputs(inp,vperm,fperm):
    x=inp.features
    feat=torch.cat((x[:,vperm,:3],x[:,vperm,3:9][:,:,fperm],x[:,vperm,9:15][:,:,fperm]),-1)
    return tasks.Inputs('xor',inp.split,feat,inp.pins[:,vperm])
