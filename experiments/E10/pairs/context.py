"""E10B. Unary and diagonal bilinear costs on the fixed 32-dimensional EBR state."""
from pathlib import Path
import sys
import os
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import arms
from arms import nn,net,torch,OUT,fit,BASE,put,read,sha
ROOT=OUT/'pairs'
OPTIONS={
    'low':('raw',.75,.0014,3),
    'base':('raw',4.,.0014,3),
    'mid':('raw',12.,.0014,3),
    'high':('raw',32.,.0014,3),
    'fast':('raw',8.,.004,3),
    'full':('raw',8.,.002,6),
    'project':('linear',8.,.0014,3),
    'projecthigh':('linear',24.,.003,3),
}


class LatentTerms(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.proj=nn.Linear(32,32,bias=False) if mode=='linear' else nn.Identity()
        self.table=nn.Embedding(18,64)
        nn.init.normal_(self.table.weight,std=.02)

    def forward(self,z,x,cos_sin):
        pins,A,rhs=net.unpack(x)
        A=A.to(z)
        counts=(A@pins[...,1:]).round().long()
        labels=counts[...,0]+3*counts[...,1]+9*rhs.round().long()
        unary,pair=self.table(labels).chunk(2,-1)
        state=self.proj(z)*pins[...,:1]
        grouped=A@state
        cross=.5*(grouped.square()-A@state.square())
        return (grouped*unary+cross*pair).sum((1,2))


def make(arm):
    mode,alpha,lr,g=OPTIONS[arm]
    with arms.patch.dict(net.GRADED,ebr=g):
        m=BASE('ebr',True,alpha)
    inner=m.head.model.inner
    assert inner.config.grad_cycles==g and inner.level.config.step_size==alpha
    inner.level.energy=LatentTerms(mode)
    return m


arms.ARMS={k:(mode,1.,alpha,lr,g) for k,(mode,alpha,lr,g) in OPTIONS.items()}
arms.OUT=ROOT
arms.DEPS=arms.DEPS+[Path(__file__)]
arms.make=make
if __name__=='__main__':
    arms.train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
