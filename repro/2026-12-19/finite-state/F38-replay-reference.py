"""Portable posthoc held grading. Python 3 and NumPy, no model/checkpoint/host required."""
from pathlib import Path
import hashlib, json
import numpy as np
P=Path(__file__).resolve().parent
S=(29,53); A=('short_spread_K8','long_endpoint_K8','long_spread_K8'); C=(4,8,16,32,64)
KEY=('full','endpoint','oracle_full','minE_full','postSET_suffix','at_SET','next_at_SET')
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
READ=lambda f:json.loads(f.read_bytes())
def main():
 for row in (P/'manifest.sha256').read_text().splitlines():
    digest,path=row.split('  ',1); assert H(P/path)==digest,path
 B=P/'held'; R=B/'observations'
 archive=READ(R/'independent-cold-proof.json')
 assert archive['terminal']==H(R/'complete.json') and (archive['all_archived_counts_equal_independent_scalar'])
 plan=READ(R/'plan.json'); rem=READ(R/'complete.json')
 assert H(R/'plan.json')==rem['plan'] and H(B/'inputs.npz')==plan['frozen_data'] and H(B/'input-only.json')==plan['bank_meta']
 with np.load(B/'inputs.npz',allow_pickle=False) as t:x,y,cell,literal=(t[h] for h in ('x','y','cells','literal_sha'))
 assert x.shape==y.shape==(384,4,2,65) and cell.shape==(384,7) and len(set(literal.tolist()))==1536
 assert (y[...,0]==-100).all()
 for i in range(len(x)):
    for variant in range(4):
        assert np.array_equal(x[i,variant,0,1:],x[i,variant,1,1:])
        assert hashlib.sha256(bytes(map(int,x[i,variant,0,1:]))).hexdigest()==literal[4*i+variant]
        for j in (0,1):
            start=int(x[i,variant,j,0])-3; assert start==j
            state=start; check=[-100]
            for op in x[i,variant,j,1:]:
                assert int(op) in (5,6,7,8)
                if op in (7,8):state=int(op)-7
                elif op==6:state ^= 1
                check.append(state+1)
            assert np.array_equal(check,y[i,variant,j])
 totals=0
 for s in S:
    for arm in A:
        raw=R/f'{s}-{arm}.npz'; rec=raw.with_suffix('.json')
        t=READ(rec); assert t['raw']==H(raw) and t['plan']==H(R/'plan.json')
        assert t['clock']['actual_level_calls']==4096
        with np.load(raw,allow_pickle=False) as z:
            p=np.stack([z[f'boards_{a}'] for a in C]); e=np.stack([z[f'energy_{a}'] for a in C])
        assert p.shape==(5,384,4,2,65) and e.shape==(5,384,4,2) and np.isfinite(e).all()
        ledger=archive['held_frequency'][str(s)][arm]['summary']
        for field in ledger:
            phase,cap,task,h=field.split(':'); i=C.index(int(cap)); h=int(h); j=1 if phase=='early' else 2
            which=(cell[:,j]==h)&(cell[:,0]==(0 if task=='RESET' else 1))
            delta=[]
            for n in np.where(which)[0]:
                at=h-int(cell[n,3])
                for v in range(4):
                    for z in range(2):
                        check=(p[:i+1,n,v,z,1:h+1]==y[n,v,z,1:h+1]).all(-1)
                        # Author's deterministic tie convention means the first actual proposal wins.
                        w=min(range(i+1),key=lambda d:(float(e[d,n,v,z]),d))
                        fst=p[i,n,v,z]; tgt=y[n,v,z]
                        delta.append((bool(check[-1]),bool(fst[h]==tgt[h]),bool(check.any()),bool(check[w]),
                          bool(task=='RESET' and np.array_equal(fst[at:h+1],tgt[at:h+1])),
                          bool(task=='RESET' and fst[at]==tgt[at]),bool(task=='RESET' and fst[at+1]==tgt[at+1])))
            assert len(delta)==ledger[field]['variants']
            nums=np.asarray(delta).sum(0).tolist()
            assert nums==[ledger[field]['all_counts'][k] for k in KEY],(s,arm,field,nums)
            totals+=len(KEY)
 print('F38: verified',len(x)*8,'held traces × two queries across six frozen replicas;',totals,'tallies exactly matched.')
if __name__=='__main__':main()
