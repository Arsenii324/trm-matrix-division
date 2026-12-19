"""E18 development-only curriculum alternatives, using the same qualified native actor and trainer."""
import argparse, inspect, math, sys
from pathlib import Path
from unittest.mock import patch
from torch.nn import functional as F
import numpy as np
import train as t
from bench_bank import check,read,sha,put

HERE=Path(__file__).resolve().parent
PROTO=HERE/'ramp-prelock.md'
SCRIPT=Path(__file__)
PROFILES=('ramp-all','ramp-prefix')
MAIN=t.train_locked; INIT=t.init_actor; SET=t.setsteps; SCHEDULE=t.make_schedule; SHAS=t.source_shas
MODS=(
("sch=make_schedule(seed); sch_sha=bank.digest(sched_bytes(sch))",
 "sch=make_schedule(seed); sch_sha=bank.digest(sched_bytes(sch)); nlabels={h:0 for h in bank.HSET}"),
("a,prof,seed,limit,pp):","a,prof,seed,limit,pp):"),
("stepn,cpu,wall,calls,example,hist=(v0[z] for z in ('opt_updates','cpu_s','wall_s','module_calls','examples','history'))",
 "stepn,cpu,wall,calls,example,hist=(v0[z] for z in ('opt_updates','cpu_s','wall_s','module_calls','examples','history'));nlabels=v0['labeled_unknown_cells'].copy()"),
("ans=torch.from_numpy(d['truth'][ix,ver].copy()).long()",
 """ans=torch.from_numpy(d['truth'][ix,ver].copy()).long()
        support=min(h,k) if prof=='ramp-prefix' else h
        if support<h:
            ans[torch.arange(B)[:,None],torch.from_numpy(d['order'][ix,support:].copy())]=-100
        nlabels[h]+=support*B"""),
("opt.param_groups[0]['lr']=SOURCE_LR[a]*.6*rate",
 "opt.param_groups[0]['lr']=SOURCE_LR[a]*.25*rate"),
("'checkpoint_last_loss':float(val.detach()),'grad_norm_uncapped':float(grad),",
 "'checkpoint_last_loss':float(val.detach()),'grad_norm_uncapped':float(grad),'labeled_unknown_cells':nlabels.copy(),"),
)
def schedule(seed):
    a=SCHEDULE(seed); r=np.random.default_rng(np.random.SeedSequence([seed,234570]))
    m=[]
    for j,(h,ix,v,_) in enumerate(a):
        if j<96:lo,hi=math.ceil(.33*h),math.ceil(.7*h)
        elif j<192:lo,hi=math.ceil(.58*h),math.ceil(1.05*h)
        else:lo,hi=h,math.ceil(1.5*h)
        cap=int(r.integers(max(8,lo),max(8,hi)+1))
        m.append((h,ix,v,cap))
    check(all(8<=cap<=math.ceil(h*1.5) for h,_,_,cap in m),'ramp bounds')
    return m
def init(a,seed,profile):
    m,w=INIT(a,seed,'alternate' if a=='attention' else 'reach')
    if a=='strm' and profile=='ramp-prefix':
        def loss(batch,y):
            logits,halt=m(batch,t.net.TRAIN_STEPS['strm'])
            grade=(batch.pins<0)&(y>=0)
            check(bool(grade.any(1).all()),'no supervision on a row')
            correct=((logits.argmax(-1)==y)|~grade).all(1).float()
            return t.net.vendor.stablemax_cross_entropy(logits,y,grade).sum()/grade.sum()+.25*F.binary_cross_entropy_with_logits(halt,correct)
        m.loss=loss
    return m,w
def steps(m,a,profile,n,k,g):
    return SET(m,a,'credit',n,k,g)
def defs(a,prof,h,k):
    return k,8
def shas():
    return SHAS()|{str(p.relative_to(t.ROOT)):sha(p) for p in (SCRIPT,PROTO)}
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--actor',choices=t.MODELS,required=True)
    a.add_argument('--profile',choices=PROFILES,required=True)
    a.add_argument('--seed',type=int,choices=t.SEEDS,required=True)
    a.add_argument('--until',type=int,choices=(192,384),required=True)
    v=a.parse_args()
    t.torch.set_num_threads(1)
    check(read(t.OUT/'preflight.json')['script']==sha(Path(t.__file__)),'main preflight source mismatch')
    code=inspect.getsource(MAIN)
    for x,y in MODS:
        check(code.count(x)==1,'native trainer adapted source anchor changed')
        code=code.replace(x,y)
    ns=dict(t.__dict__)
    ns.update(init_actor=init,make_schedule=schedule,setsteps=steps,train_config=defs,source_shas=shas)
    exec(compile(code,str(SCRIPT)+':exact guarded training tape delta','exec'),ns)
    with patch.object(t,'train_locked',ns['train_locked']),patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
        t.fit_job(v.actor,v.profile,v.seed,v.until)
if __name__=='__main__':main()
