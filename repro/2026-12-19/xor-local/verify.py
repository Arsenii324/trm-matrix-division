from pathlib import Path
import sys,numpy as np
P=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()/'U23'
def reestimate():
 # Strict fit-side access list: public triple addresses + RHS; single legal demonstration and unlabelled controls; disjoint shard IDs. No row predicate, score oracle, or target-bank access here.
 x=np.load(P/'train-inputs.npz');A=x['A']; b=x['b']
 dr=np.load(P/'train-draws.npz');w=dr['single'];z=dr['noise'];s=dr['shard']
 G=np.zeros((8,16,16));h=np.zeros((8,16));ns=np.zeros(8)
 for i in range(len(b)):
  t=np.transpose(np.nonzero(A[i]))[:,1].reshape(-1,3)
  y=b[i,b[i]>=0]; assert t.shape==(len(y),3)
  words=np.r_[w[i],z[i]].astype(int)
  codes=8*y+sum(((words[:,None]>>t[:,k])&1)*(2**k) for k in range(3))
  feats=np.array([np.bincount(cc,minlength=16) for cc in codes])*np.sqrt(8)/len(y)
  dx=feats[0]-feats[1:];G[s[i]]+=dx.T@dx;h[s[i]]+=dx.sum(0);ns[s[i]]+=len(dx)
 G,h,ns=[np.concatenate([a,a.sum(axis=0,keepdims=True)]) for a in (G,h,ns)]
 return np.stack([np.linalg.solve(g/n+0.0001*np.eye(16),u/n) for g,u,n in zip(G,h,ns)])
def replay(v):
 cb=np.load(P/'fresh-inputs.npz');tri=cb['tri'];b=cb['rhs'];known=cb['known']
 exact=0;one_groups=(0,12,24,36,48,60)
 for g in one_groups:
  d=np.load(P/('grade-%02d.npz'%(6*(g//6))));rec=d['out'][g%6];meta=d['meta'][g%6];active=b[g]>=0;t=tri[g,active];rhs=b[g,active]
  for vi in range(3):
   bits=(np.arange(65536,dtype='i4')[:,None]>>np.arange(16))&1; k=known[g,vi];use=k>=0
   w=np.flatnonzero((bits[:,use]==k[use]).all(1))
   rng=np.random.default_rng(np.random.SeedSequence([23001671,0,g,vi]));w=w[rng.permutation(len(w))]
   bits=bits[w];code=8*rhs+(bits[:,t]@np.array([1,2,4]));assert code.shape==(len(w),len(rhs))
   # Evaluation-only independent row checker. This is absent from reestimate().
   good=np.all(np.bitwise_xor.reduce(bits[:,t],axis=2)==rhs,axis=1)
   scores=np.zeros((len(w),9))
   for j in range(len(t)):scores+=np.sqrt(8)*v[:,code[:,j]].T/len(t)
   for k,n in enumerate((len(w),128)):
    assert n==meta[vi,k,0] and good[:n].sum()==meta[vi,k,1]
    for s in range(9):
     sc=scores[:n,s];out=rec[vi,k,s,1,3];valid=good[:n]
     tol=1e-9*max(1,max(abs(sc.min()),abs(sc.max())));best=sc>=sc.max()-tol;idx=np.nonzero(best)[0]
     separate=bool(valid.any() and (~valid).any() and sc[valid].min()>sc[~valid].max()+tol)
     got=(len(idx),int(valid[idx].sum()),int(w[idx[0]]),int(valid[idx[0]])+2*int(separate))
     assert tuple(out)==got,(g,vi,k,s,got,out.tolist());exact+=1
 return exact
v=reestimate();ref=np.load(P/'coefficients.npz')['coef'][:,1,3];err=float(abs(v-ref).max());assert err<1e-8
n=replay(v);assert n==324;print('PASS: independently estimated coefficients max abs error',err,'; six fixed evaluation groups × 3 pin views × 2 pools × 9 fits =',n,'/324 exact records')
