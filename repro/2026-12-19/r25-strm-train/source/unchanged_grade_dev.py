"""Finite DEV only; identical archived native inference and actual call accounting."""
import argparse, hashlib, inspect
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import fit_native as f
import l19_infer as g
from bench_bank import check,read,sha,put,savez

CAPS=(1,2,4,8,12,16,24,32,48,64,96,128,160)
V=("none","one-third","two-thirds")
def one_view():
    text=inspect.getsource(g.infer)
    for old,new in (("Q,H,W=A.shape;last","Q,H,W=A.shape;V=b.shape[1];last"),("b.shape==(Q,2,h)","V in (1,2) and b.shape==(Q,V,h)"),
                    ("range(2):","range(V):"),("raw.shape==(Q,2,len(caps),W)","raw.shape==(Q,V,len(caps),W)"),
                    ("counts==2*J*last","counts==V*J*last"),("/(Q*2)","/(Q*V)")):
        check(text.count(old)==1,'native view adapter changed')
        text=text.replace(old,new)
    local=dict(g.__dict__)
    exec(compile(text,str(Path(g.__file__))+':literal one-/two-view adapter','exec'),local)
    return local['infer']
infer=one_view()

def select_rows(ids,cap,m):
    check(len(set(ids))==len(ids) and cap<=len(ids),'not uniquely sized DEV geometry')
    return np.asarray(sorted(range(len(ids)),key=lambda i:hashlib.sha256(b'R25-DEV-first-v1:'+str(m).encode()+b':'+bytes(ids[i])).digest())[:cap])

def contents(dp,n,m,cap):
    r=read(dp/'registration.json');leaf=r['roles']['dev'][f'n{n}-m{m}']
    f0=dp/leaf['filename']
    check(f0.parent.resolve()==dp.resolve() and f0.name.startswith('dev-') and sha(f0)==leaf['sha'],'DEV custody')
    with np.load(f0,allow_pickle=False) as ff:
        keys=('A','b','known','truth','active','ids')
        q=select_rows(ff['ids'],cap,m)
        x={k:ff[k][q] for k in keys}
    A,b,P,y,r=(x[k] for k in ('A','b','known','truth','active'))
    check(A.shape==(cap,m,f.N) and b.shape==(cap,m) and P.shape==(cap,3,f.N)
          and y.shape==(cap,f.N) and r.shape==(cap,f.N) and (A.sum(2)==3).all()
          and (((P>=0)&r[:,None,:]).sum(2)==[0,n//3,2*n//3]).all() and (P[~np.broadcast_to(r[:,None],P.shape)]>=0).all()
          and ((P<0)|(P==y[:,None,:])).all() and np.array_equal(((A*y[:,None]).sum(2)&1),b),'wrong or leaked DEV shape')
    return x,leaf['sha']

def load(leaf):
    s=read(leaf); mf=s['manifest']; weights=leaf.with_name(f'{s["steps"]}.pt')
    check(leaf.parent.parent.parent==f.OUT and sha(weights)==s['weights'] and mf['source']==f.code_sources()
          and mf['host']==f.t.stack_info(),'unrelated or changed weight checkpoint')
    a=mf['actor']
    model,_=f.fresh(a,mf['seed'],mf['recipe'])
    state=torch.load(weights,map_location='cpu',weights_only=True)
    check(state['manifest']==mf,'model manifest changed')
    model.load_state_dict(state['state'],strict=True)
    check(state['state_sha']==f.t.fp(model),'model bytes not reconstructed')
    return model,mf,s['weights'],s['steps']

def grade(leaf,dp,screen,alpha):
    p0=f.OUT/'dev'; p0.mkdir(parents=True,exist_ok=True)
    out=p0/f'{leaf.parent.name}--{leaf.stem}--N{screen}--alpha{alpha}.json'
    check(not out.exists(),'already recorded DEV selection base')
    model,mf,weight,dose=load(leaf)
    n=mf['n']; a=mf['actor']; s=mf['seed']
    check(alpha in {'strm':(0,),'attention':(48,64),'pairs':(32,48)}[a],'unregistered inference scaler')
    ca=tuple(k for k in CAPS if k <= (128 if screen==48 else 160))
    rec={}; raw={}
    for m in f.SHAPES[n]:
      x,target=contents(dp,n,m,screen); starts=[]
      A=x['A']; rhs=x['b']; truth=x['truth']
      for vi,label in enumerate(V):
        known=x['known'][:,vi]
        y,clock=infer(model,a,dict(A=A,b=rhs[:,None],known=known),s,m,ca,
                      batch=8,mult=None if a=='strm' else alpha/f.t.alpha(a,'reach'))
        starts.append(clock['start_sha'])
        check(y.shape==(screen,1,len(ca),f.N) and ((known[:,None,None]<0)|(y==known[:,None,None])).all()
              and np.isin(y,[0,1]).all() and clock['microsteps']==max(ca) and clock['n_chains']==1,'not actual paired single K trajectory')
        q=y[:,0].astype(np.int16)
        clauses=((q@A.astype(np.int16).transpose(0,2,1))&1)==rhs[:,None]
        exact=clauses.all(2)
        check(np.array_equal(exact,(q==truth[:,None]).all(2)),'unique planted witness disagrees with literal witness')
        free=known<0
        data=dict(n=screen,formulas=m,raw_shape=list(q.shape),clock=clock,dev_sha=target,whole=exact.sum(0).tolist(),
                  correct_clauses=clauses.sum((0,2)).tolist(),free_bits_hit=((q==truth[:,None])&free[:,None]).sum((0,2)).tolist(),
                  free_bits_total=int(free.sum()),lost_at_next=(exact[:,:-1]&~exact[:,1:]).sum(0).tolist(),
                  gained_at_next=(~exact[:,:-1]&exact[:,1:]).sum(0).tolist(),
                  visit_oracle=int(exact.any(1).sum()))
        rec[f'm{m}-{label}']=data
        raw[f'm{m}-{label}-boards']=q.astype(np.uint8)
        raw[f'm{m}-{label}-ids']=x['ids']
      check(all(z==starts[0] for z in starts),'EBR starts drift across identical underlying geometry views')
    artifact=out.with_suffix('.npz'); savez(artifact,**raw,caps=np.asarray(ca))
    positions=[ca.index(k) for k in (32,64,128)]
    rated=lambda v:sum(v['whole'][i] for i in positions)/(len(positions)*v['n'])
    res=dict(scope='random DEV only; no held or chains admitted',manifest=mf,train_dose=dose,weight_sha=weight,
         alpha=alpha,caps=ca,raw_sha=sha(artifact),cells=rec,selection_macro_equal_clause_count_visibility=float(np.mean([rated(v) for v in rec.values()])))
    put(out,res);print('REAL DEV SEALED',out.name,sha(out),res['selection_macro_equal_clause_count_visibility'],flush=True)

def main():
    q=argparse.ArgumentParser();q.add_argument('--stage',type=Path,required=True);q.add_argument('--data',type=Path,required=True)
    q.add_argument('--screen',type=int,choices=(48,96),required=True);q.add_argument('--alpha',type=int,required=True)
    v=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with patch.object(f.t.net,'unpack',f.t.unpack),patch.object(f.t.net.RawRows,'bind',f.t.bind):
        grade(v.stage.resolve(),v.data.resolve(),v.screen,v.alpha)
if __name__=='__main__':main()
