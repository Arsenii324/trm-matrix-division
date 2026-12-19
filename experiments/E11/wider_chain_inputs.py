"""Finite noiseless paired path construction only, no model/scores."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'artifacts/E11/wider-H12-H24-H64'
P=Path(__file__).with_name('wider-H12-H24-H64-prelock.md')
SEED=20261219102533; Hs=(12,24,64); C=64
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
READ=lambda f:json.loads(f.read_text())
def key(A,b,k):
    rs=sorted((bytes(row),int(v)) for row,v in zip(A,b,strict=True))
    a=hashlib.sha256();a.update(len(k).to_bytes(4,'little'));a.update(len(rs).to_bytes(4,'little'));a.update(k.tobytes())
    for row,v in rs:a.update(row);a.update(bytes([v]))
    return a.hexdigest()
def structural(A,k):
    return key(A,np.zeros(len(A),dtype=np.int8),(k<0).astype(np.int8))
def verify_solution(a,b,k):
    n=len(k);h=len(a)
    out=k.astype(np.int8,copy=True);u=set(range(h));progress=[]
    # Strict exact degree-one propagation checked independent of stored path/permutation.
    for q in range(h):
        active=[(i,np.flatnonzero(a[i] & (out<0))) for i in u]
        one=[(i,j[0]) for i,j in active if len(j)==1]
        assert len(one)==1
        i,j=one[0];known=(a[i]!=0)&(out>=0);out[j]=(int(b[i])-(int(out[known].sum())%2))%2;u.remove(i)
        progress.append(int(j))
    assert len(u)==0 and (out>=0).all() and (a.astype(np.int64)@out%2==b).all()
    return out,progress
def raw_rank(a,known):
    a=a[:,known<0].copy(); r=0
    for j in range(a.shape[1]):
        hit=np.flatnonzero(a[r:,j])
        if not len(hit):continue
        pos=r+hit[0];a[[r,pos]]=a[[pos,r]]
        for k in np.flatnonzero(a[:,j]):
            if k!=r:a[k]^=a[r]
        r+=1
    return r
def generate(h):
    n=2*h+1; r=np.random.default_rng(SEED+h); rows=[];seen=set();skeletons=set()
    for _i in range(C):
     for _ in range(1000):
        label=r.permutation(n); free=label[:h]; pin=label[h:]
        truth=r.integers(0,2,size=n,dtype=np.int8)
        k=truth.copy();k[free]=-1
        a=np.zeros((h,n),dtype=np.int8)
        a[0,[free[0],pin[0],pin[1]]]=1
        for t in range(1,h): a[t,[free[t-1],free[t],pin[t+1]]]=1
        order=r.permutation(h);a=a[order];root=int(np.flatnonzero(order==0)[0])
        b=(a.astype(np.int64)@truth%2).astype(np.int8); alt=b.copy();alt[root]^=1
        idea=truth.copy();idea[free]^=1;kk=tuple(key(a,y,k) for y in (b,alt));z=structural(a,k)
        if z not in skeletons and seen.isdisjoint(kk):break
     else:raise ValueError('unique geometry draw bound')
     seen.update(kk);skeletons.add(z)
     rows.append((a,np.stack((b,alt)),k,np.stack((truth,idea)),free,root,kk,z))
    fields=('A','b','known','truth','path','root','ids','skeleton_sha')
    return {f:np.stack(a) for f,a in zip(fields,zip(*rows),strict=True)}
def validate(h,d):
    A,b,k,y,p,v,z,g=(d[t] for t in ('A','b','known','truth','path','root','ids','skeleton_sha'))
    n=2*h+1
    assert (A.shape,b.shape,k.shape,y.shape,p.shape,v.shape,z.shape)==((C,h,n),(C,2,h),(C,n),(C,2,n),(C,h),(C,),(C,2))
    assert np.unique(z).size==2*C and np.unique(g).size==C
    assert (A.sum(-1)==3).all() and ((k<0).sum(-1)==h).all() and (A.sum(1)[k>=0]==1).all()
    assert np.array_equal(y[:,0]!=y[:,1],k<0)
    for i in range(C):
        assert np.array_equal(np.flatnonzero(b[i,0]!=b[i,1]),[v[i]])
        assert ((k[i]<0)|(y[i]==k[i])).all() and raw_rank(A[i],k[i])==h
        for j in (0,1):
            o,s=verify_solution(A[i],b[i,j],k[i])
            assert np.array_equal(o,y[i,j]) and np.array_equal(s,p[i]) and key(A[i],b[i,j],k[i])==z[i,j]
        assert structural(A[i],k[i])==g[i]
    return dict(n=n,real_equations=h,named_unique_geometries=C,paired_inputs=2*C,observed_anchors=h+1,
         each_observed_anchor_used_once=True,unique_pinned_completion_rank_and_two_truth_checks=True)
def main(check):
    old0=ROOT/'artifacts/E11/bank.npz';old1=ROOT/'artifacts/E11/length-matched/bank.npz'
    assert H(old0)=='d8e06b8b496c252686c80d0c9f0e2de8ec080b5da89ab9d0b5df7fb88e6553e5'
    assert H(old1)=='69e24d97702a96465e59d45e21785b044b0770348df987db1ea09f6c7d430d87'
    d={}
    with (D/'inputs.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for h in Hs:
            dest=D/f'H{h}-inputs.npz'
            if check:
                with np.load(dest,allow_pickle=False) as t:data=dict(t)
            else:
                assert not dest.exists();data=generate(h)
            info=validate(h,data)
            if not check:
                with dest.open('xb') as f:np.savez_compressed(f,**data);f.flush();os.fsync(f.fileno())
            d[str(h)]={'data_sha':H(dest),**info}
        result=dict(primary_inputs=d,scope='primary single chain, source-native outputs never opened',
         seed=SEED,exact_structural_named_dedupe=True,no_hypers_over_heldout=True,source_hash=H(Path(__file__)),prelock=H(P),
         old_banks_exact_named_disjoint_due_shape={str(p.relative_to(ROOT)):H(p) for p in (old0,old1)},
         model_never_sees_root_or_difficulty_order_or_labels=True)
        dst=D/'input-only.json'
        if check:assert READ(dst)==result
        else:
            with dst.open('x') as out:json.dump(result,out,sort_keys=True,allow_nan=False);out.write('\n');out.flush();os.fsync(out.fileno())
    print('frozen wide input only',H(dst),d)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--check-only',action='store_true');p=a.parse_args();main(p.check_only)
