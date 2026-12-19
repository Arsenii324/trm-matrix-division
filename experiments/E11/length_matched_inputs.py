"""Input-only E11 length-matched panel; no fit/model/archive predictions opened."""
from collections import Counter
import argparse,fcntl,hashlib,itertools,json,os
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parents[2]
A=P/'artifacts'; D=A/'E11'/'length-matched'; old=A/'E11'
PROTOCOL=Path(__file__).with_name('length-matched-prelock.md')
L=((1,5),(2,4),(3,3),(6,0));N=96;SEED=202612190959917
PHI=(1<<np.arange(16,dtype=np.uint32))
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
READ=lambda f:json.loads(f.read_bytes())
def named(rows,b,h):
  r=rows.astype(np.uint32)@PHI; k=(h>=0).astype(np.uint32)@PHI;v=(h==1).astype(np.uint32)@PHI
  pairs=tuple(sorted((int(r0),int(b0)) for r0,b0 in zip(r,b,strict=True) if b0>=0))
  assert len(pairs)==len(set(pairs))
  structural=(int(k),tuple(p[0] for p in pairs))
  signed=(int(k),int(v),pairs)
  return structural,signed

def digest(s):
  return hashlib.sha256(json.dumps(s,separators=(',',':')).encode()).hexdigest()

def previous():
 origin=P/'experiments/colab-sapfir05-xor-20261218/frozen'
 base=A/'E07'; c=A/'E09/cram'; g=A/'E09/graph/joint'; e=A/'E10/comparison'
 expected={base/(s+'.npz'):READ(base/'bank.json')[s]['sha'] for s in ('train','dev','test')}
 expected.update({origin/(s+'.npz'):READ(origin/'manifest.json')['arrays'][s]['file_sha256'] for s in ('train','dev','test')})
 expected.update({A/'E08/test.npz':READ(A/'E08/test.json')['test_sha'],c/'dev.npz':READ(c/'dev.json')['sha'],
   c/'held.npz':READ(c/'held.json')['sha'],e/'test.npz':READ(e/'bank.json')['sha'],
   old/'bank.npz':'d8e06b8b496c252686c80d0c9f0e2de8ec080b5da89ab9d0b5df7fb88e6553e5',
   g/'test.npz':None})
 raw=set();sign=set();log={}
 for p,v in expected.items():
  f=H(p); assert v is None or f==v
  with np.load(p,allow_pickle=False) as t:aa,rr,hh=(t[k] for k in ('A','b','known'))
  if rr.ndim==2: rr=rr[:,None,:]
  if hh.ndim==2: hh=np.broadcast_to(hh[:,None],(len(hh),rr.shape[1],16))
  assert aa.shape==(len(rr),20,16) and rr.shape[-1]==20 and hh.shape[:2]==rr.shape[:2]
  count=0
  for a,ri,hi in zip(aa,rr,hh,strict=True):
   for r,h in zip(ri,hi,strict=True):
    # Other-format cohorts can be compared on signed/unsigned names without using their targets.
    p0,p1=named(a,r,h);raw.add(p0);sign.add(p1);count+=1
  log[str(p.relative_to(P))]=dict(file_sha=f,board_input_rows_no_labels=count,replayed_prior_manifest=v is not None)
 return raw,sign,log

def pure_topology(r,group,order):
 l=L[group];n0,n1=l
 names=r.permutation(16); free=names[:6]; observed=names[6:]
 paths=(free[:n0],free[n0:]); pool=iter(observed)
 src=np.zeros((20,16),np.uint8); roots=[]
 u=0
 for path in paths:
  if len(path)==0:roots.append(-1);continue
  roots.append(u)
  for j,bit in enumerate(path):
   if j==0:n=[int(bit),int(next(pool)),int(next(pool))]
   else:n=[int(bit),int(path[j-1]),int(next(pool))]
   src[u,n]=1;u+=1
 perm=r.permutation(6); src[:6]=src[perm]
 roots=[-1 if f<0 else int(np.flatnonzero(perm==f)[0]) for f in roots]
 truth=r.integers(0,2,size=16,dtype=np.int8); h=np.full(16,-1,np.int8);h[observed]=truth[observed]
 b=np.full(20,-1,np.int8);b[:6]=(src[:6]@truth)%2
 bs=np.repeat(b[None],3,0); hs=np.repeat(h[None],3,0); ys=np.repeat(truth[None],3,0)
 bs[1,roots[0]]^=1;ys[1,paths[0]]^=1
 if n1:
   bs[2,roots[1]]^=1;ys[2,paths[1]]^=1
   unused=-1
 else:
   none=observed[src[:,observed].sum(0)==0]
   assert len(none)==3
   unused=int(r.choice(none));hs[2,unused]^=1;ys[2,unused]^=1
 path_order=np.full((2,6),-1,np.int8)
 for j,path in enumerate(paths):path_order[j,:len(path)]=path
 return src,bs,hs,ys,path_order,np.asarray(roots,np.int8),unused

def degree_one(a,b,h):
 # Independent finite forward-elimination certification, only labels, no model inference.
 q=h.astype(np.int16).copy();count=0
 for _ in range(6):
  for row,rhs in zip(a[:6],b[:6],strict=True):
   mask=row.astype(bool); unknown=np.flatnonzero(mask&(q<0))
   if len(unknown)==1:
    q[unknown[0]]=(int(rhs)-int(q[mask&(q>=0)].sum()))%2;count+=1
 assert count==6 and ((a[:6]@q)%2==b[:6]).all()
 return q

def verify(u):
 A,b,h,y,O,R,G,Lenv,K,ids=(u[k] for k in ('A','b','known','truth','order','roots','group','lengths','unused_known','ids'))
 assert A.shape==(4*N,20,16) and b.shape==(4*N,3,20) and h.shape==y.shape==(4*N,3,16)
 assert O.shape==(4*N,2,6) and R.shape==(4*N,2)
 assert tuple(np.bincount(G))==(N,)*4
 assert len(np.unique(ids))==4*N*3
 assert (A[:,:6].sum(-1)==3).all() and (A[:,6:]==0).all() and (b[:,:,6:]==-1).all()
 assert ((h<0).sum(-1)==6).all() and ((h<0)|(h==y)).all()
 assert ((A[:,None,:6]*y[:,:,None,:]).sum(-1)%2==b[:,:,:6]).all()
 for i,c in enumerate(G):
  t0,t1=L[c]; free=h[i,0]<0
  q=O[i];p0=q[0,:t0];p1=q[1,:t1];
  assert Lenv[i].tolist()==[t0,t1] and np.array_equal(np.sort(np.r_[p0,p1]),np.flatnonzero(free))
  assert (A[i,:,:][:,~free].sum(0)<=1).all() and set(np.flatnonzero(y[i,0]!=y[i,1]))==set(p0)
  assert np.flatnonzero(b[i,0]!=b[i,1]).tolist()==[int(R[i,0])] and np.array_equal(h[i,0],h[i,1])
  real=sorted(tuple(np.flatnonzero(row&free)) for row in A[i,:6])
  wanted=[]
  for seg in (p0,p1):
   if len(seg):
    wanted.append((int(seg[0]),));wanted.extend(tuple(sorted((int(p),int(q)))) for p,q in zip(seg[:-1],seg[1:],strict=True))
  assert real==sorted(wanted)
  assert np.flatnonzero(A[i,R[i,0]]&free).tolist()==[int(p0[0])]
  if t1:
   assert R[i,1]>=0 and np.flatnonzero(A[i,R[i,1]]&free).tolist()==[int(p1[0])]
   assert np.flatnonzero(b[i,0]!=b[i,2]).tolist()==[int(R[i,1])] and np.array_equal(h[i,0],h[i,2])
   assert set(np.flatnonzero(y[i,0]!=y[i,2]))==set(p1) and K[i]==-1
   assert int((A[i,:6]&(h[i,0]>=0)).sum())==8
  else:
   assert R[i,1]==-1 and K[i]>=0 and not A[i,:,K[i]].any()
   assert (b[i,2]==b[i,0]).all() and np.flatnonzero(h[i,0]!=h[i,2]).tolist()==[int(K[i])]
   assert np.flatnonzero(y[i,0]!=y[i,2]).tolist()==[int(K[i])]
   assert int((A[i,:6]&(h[i,0]>=0)).sum())==7
  for v in (0,1,2):
   assert np.array_equal(degree_one(A[i],b[i,v],h[i,v]),y[i,v])
   assert ids[i,v]==digest(named(A[i],b[i,v],h[i,v])[1])
 return dict(geometries=len(A),views=len(A)*3,actual_rows=6,archive_rows=20,variables=16,known_pins=10,
             ordered_components=[list(z) for z in L],per_length_shape=N,infeasible_variable_counts=0,
             independent_degree_one_word_check_pass=True,distinct_anchor_uses_within_each_geometry=True)

def build(seen,sign,old_info):
 rng=np.random.default_rng(SEED);result=[];reject=Counter(); old_raw=set(seen);old_sign=set(sign)
 for group in range(len(L)):
  for j in range(N):
   for _ in range(1000):
    a,b,h,y,o,r,u=pure_topology(rng,group,j); keys=[named(a,z,x) for z,x in zip(b,h,strict=True)]
    assert len(set(k[0] for k in keys))==1 and len(set(k[1] for k in keys))==3
    if keys[0][0] not in seen and not any(k in sign for _,k in keys):break
    reject[group]+=1
   else:raise ValueError('geometry collision loop bounded')
   for k,v in keys:seen.add(k);sign.add(v)
   result.append((a,b,h,y,o,r,group,L[group],u,np.asarray([digest(v) for _,v in keys],dtype='U64')))
 s={k:np.stack(e) for k,e in zip(('A','b','known','truth','order','roots','group','lengths','unused_known','ids'),zip(*result),strict=True)}
 assert len(seen)-len(old_raw)==4*N and len(sign)-len(old_sign)==4*N*3
 return s,dict(older_named_unsigned_unique=len(old_raw),older_named_signed_unique=len(old_sign),rejected_structural_attempts=dict(reject),
              named_exact_exclusions=old_info,abstract_isomorphism_excluded_claim=False)

def main(replay):
 assert H(PROTOCOL)=='cb8ca36f1c11163c44bf330145cd5edb41e54d2c1d07ff4f9d014e327ba9d757'
 D.mkdir(mode=0o700,parents=True,exist_ok=True)
 with (D/'inputs.lock').open('a') as lock:
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=D/'bank.npz'; q=D/'input-only.json'; raw,sig,notes=previous()
    u,s=build(raw,sig,notes); proof=verify(u)
    if replay:
       with np.load(p,allow_pickle=False) as f:assert set(f.files)==set(u) and all(np.array_equal(f[k],z) for k,z in u.items())
    else:
       assert not p.exists() and not q.exists()
       temp=p.with_suffix('.partial')
       with temp.open('xb') as f:np.savez_compressed(f,**u);f.flush();os.fsync(f.fileno())
       temp.replace(p)
    r=dict(bank_sha=H(p),prelock_sha=H(PROTOCOL),source_sha=H(Path(__file__)),registered_rng_seed=SEED,proof=proof,exclusion=s,
     single_unused_pin_change_copies_observed_bit_not_causal_credit=True,
     input_schema='A static, b/known/truth three, order two and -1 pads, roots rows after random shuffle; pass only A/RHS/known as features',
     generated_bank_not_scored=True)
    b=(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if replay:assert q.read_bytes()==b
    else:
      with q.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    print('E11 matched length clean input-only',H(q),H(p),proof,'scope', len(notes),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');main(p.parse_args().check_only)
