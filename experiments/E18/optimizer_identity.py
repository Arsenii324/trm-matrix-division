"""Small independent E18 engine equivalence: real gradient work and exact fresh-process-style restore."""
import copy,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import train as t
import ramp
from bench_bank import check,make,put,sha
DEST=t.OUT/'qualified-resume.json'
H=(12,24)
B=3
def work(model,a,p,optim,k,u,ans,g):
    h=(u.pins.shape[-1]-1)//2
    if a=='strm': t.net.TRAIN_STEPS[a]=k
    (ramp.steps if p.startswith('ramp-') else t.setsteps)(model,a,p,2*h+1,k,g)
    model.train()
    obj=model.block if a=='strm' else t.inner(model).level
    calls=[]
    def visit(mod,args,output):
        x=args[0]
        calls.append((x.shape[0],torch.is_grad_enabled()))
    optim.zero_grad(set_to_none=True)
    with obj.register_forward_hook(visit):
        val=model.loss(u.batch(torch.arange(B)),ans)
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
    exact=(
        [(B,False)]*(k-g)+[(B,True)]*g if a=='strm'
        else [(2*B,False)]*k+[(B,False)]*(k-g)+[(B,True)]*g)
    check(calls==exact,f'actual no-grad/graded model calls != named graph budget: {calls}')
    return dict(loss=float(val.detach()),weights=t.fp(model),calls=calls)
def data(h):
    x=make(h,B,819113+h,set())
    u=t.tensors(x['A'],x['b'][:,0],x['known'],'train')
    return u,torch.from_numpy(x['truth'][:,0].copy()).long(),x['order']
def same_adam(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_adam(a[k],b[k])for k in a)
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(same_adam(x,y)for x,y in zip(a,b,strict=True))
    return a==b
def run():
    torch.set_num_threads(1)
    report={}
    with patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
        for a in t.MODELS:
            for p in (('credit' if a!='attention' else 'alternate'),'ramp-prefix'):
                init=ramp.init if p.startswith('ramp-') else t.init_actor
                m,_=init(a,11,p)
                mini=lambda m:torch.optim.AdamW(m.parameters(),lr=.0002,weight_decay=.01)
                opt=mini(m)
                def one(m,j,opt):
                    h=H[j];u,ans,order=data(h)
                    k=(8,11)[j];g=8 if 'prefix' in p or p=='credit' else 3
                    if p.startswith('ramp-'):
                        ans[torch.arange(B)[:,None],torch.from_numpy(order[:,k:].copy())]=-100
                    return work(m,a,p,opt,k,u,ans,g)
                first=one(m,0,opt)
                saved={'weights':copy.deepcopy(m.state_dict()),'rng':torch.random.get_rng_state().clone(),
                       'adam':copy.deepcopy(opt.state_dict()),
                       'sxm':None if a=='strm' else copy.deepcopy(t.inner(m).explore_state_dict())}
                wanted=one(m,1,opt)
                m2,_=init(a,11,p); opt2=mini(m2)
                m2.load_state_dict(saved['weights'],strict=True);opt2.load_state_dict(saved['adam'])
                torch.random.set_rng_state(saved['rng'])
                if a!='strm':t.inner(m2).load_explore_state_dict(saved['sxm'])
                got=one(m2,1,opt2)
                check(wanted==got and same_adam(opt.state_dict(),opt2.state_dict()),'exact reconstructed optimizer model path diverges')
                report[f'{a}-{p}']=dict(physical_first=first,physical_same_after_shape_change=got,
                                      all_AdamW_state_bit_identical=True)
    put(DEST,dict(rows=report,preflight_only=True,full_procedure_source=sha(Path(__file__)),operators=t.source_shas()))
    print('exact no-grad and recompute calls; uninterrupted versus reconstructed second optimizer update',sha(DEST),flush=True)
if __name__=='__main__':run()
