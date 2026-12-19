"""Small fixed graph EBR adaptation. No analytical truth tables or computed bits as features."""
from pathlib import Path
import sys
import json
import math
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/E09/graph'))
import fit
import net
from fit import torch,np,sha,read,put,raw,graph_tensors
from torch import nn
from torch.nn import functional as F
OUT=ROOT/'artifacts/E10'
BASE=fit.build
# encoding, magnitude of observed embedding, step, learning rate, gradient cycles
ARMS={
    'set':('sum',1.,24,.0014,3),
    'setfast':('sum',1.,96,.003,3),
    'setlow':('sum',1.,8,.0014,3),
    'setfull':('sum',1.,48,.002,6),
    'setlinear':('linear',1.,48,.002,3),
    'setnoise':('noise',1.,24,.0014,3),
    'tag':('attn',4.,22.443305510738277,.0014,3),
    'clamp':('clamp',1.,22.443305510738277,.0014,3),
    'clampfast':('clamp',4.,64,.003,3),
}
DEPS=[Path(__file__),Path(net.__file__),Path(fit.__file__),fit.E07/'train.npz',fit.CRAM/'dev.npz',fit.DEPS_LOCK]


class FactorScalar(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.variable=nn.Linear(32,32)
        self.term=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1,bias=False))

    def forward(self,z,x,cos_sin):
        pins,A,rhs=net.unpack(x)
        A=A.to(z)
        v=self.variable(z)
        if self.mode!='linear':
            v=F.silu(v)
        if self.mode!='noise':
            v=v*pins[...,:1]
        grouped=A@torch.cat((pins,v),-1)
        return self.term(torch.cat((grouped,rhs[...,None]),-1)).sum((1,2))


class FixedInputs(net.GraphEnergy):
    def __init__(self,mode,strength):
        super().__init__(True)
        self.mode=mode
        self.strength=strength

    def forward(self,z,x,cos_sin):
        pins,A,rhs=net.unpack(x)
        if self.mode=='clamp':
            z=z*pins[...,:1]
        v=z+self.strength*self.pins(pins)
        f=self.strength*self.rhs(torch.stack((1-rhs,rhs),-1))
        v,f=self.block(v,f,A,True)
        return self.n_head(v).squeeze(-1).mean(-1)+self.f_head(f).squeeze(-1).mean(-1)


def make(arm):
    mode,strength,alpha,lr,g=ARMS[arm]
    with patch.dict(net.GRADED,ebr=g):
        m=BASE('ebr',True,alpha)
    inner=m.head.model.inner
    assert inner.config.grad_cycles==g and inner.level.config.step_size==alpha
    inner.level.energy=FixedInputs(mode,strength) if mode in ('attn','clamp') else FactorScalar(mode)
    return m


def pulse(arm):
    torch.manual_seed(11)
    x=graph_tensors(raw(fit.E07/'train.npz'),'train').features[:6]
    energy=make(arm).head.model.inner.level.energy
    z=torch.randn(6,16,32,requires_grad=True)
    s=energy(z,x,None)
    g,=torch.autograd.grad(s.sum(),z,create_graph=True)
    mixed=torch.autograd.grad(g.square().sum(),list(energy.parameters()),allow_unused=True)
    assert all(v is None or torch.isfinite(v).all() for v in mixed)
    assert any(v is not None and v.abs().sum()>0 for v in mixed)
    if ARMS[arm][0] not in ('noise','attn'):
        assert g[x[...,0]==0].abs().max()==0
    v=energy.double()
    d=torch.randn_like(z).double()
    a=z.detach().double().requires_grad_()
    e=v(a,x.double(),None)
    ga,=torch.autograd.grad(e.sum(),a)
    slope=(v(a+1e-5*d,x.double(),None)-v(a-1e-5*d,x.double(),None))/2e-5
    assert torch.allclose(slope,(ga*d).sum((1,2)),atol=1e-8,rtol=1e-6)
    return dict(arm=arm,config=ARMS[arm],params=sum(v.numel() for v in make(arm).parameters()),
                rms_free_update=float(g.detach()[x[...,0]==1].square().mean().sqrt())*ARMS[arm][2])


def train(arm,seed,end):
    torch.set_num_threads(1)
    cfg=ARMS[arm]
    path=OUT/arm
    path.mkdir(exist_ok=True,parents=True)
    preflight=path/'preflight.json'
    data=dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in DEPS},
              alpha=cfg[2],pulse=pulse(arm))
    if preflight.exists():
        assert read(preflight)==json.loads(json.dumps(data))
    else:
        put(preflight,data)
    def build(method,route,alpha):
        assert method=='ebr' and route and alpha==cfg[2]
        return make(arm)
    with patch.multiple(fit,OUT=path,DEPS_LOCK=preflight,build=build,LR=cfg[3]),patch.dict(net.GRADED,ebr=cfg[4]):
        fit.fit('ebr','masked',seed,end)


if __name__=='__main__':
    train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
