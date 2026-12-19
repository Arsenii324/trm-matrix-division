"""Recount the committed frozen 3-XOR boards. Never trains or solves."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
Q=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(i):
    p=Q/i['file']
    assert Q in p.resolve().parents and p.is_file() and p.stat().st_size==i['bytes'] and sha(p)==i['sha256'],p
    with np.load(p,allow_pickle=False) as pp:return {k:pp[k] for k in pp.files}
def key(row):
    return row['fit_id'],row['panel_id'],row['view'],int(row['K']),row['metric']
def main():
    j=json.loads((Q/'receipt.json').read_bytes()); ks=j['K']; want={}
    with gzip.open(Q/'metrics.csv.gz','rt',newline="") as f:
        for v in csv.DictReader(f):
            if v['metric'] in ('witness','both_whole','both_far'):
                k=key(v);assert k not in want;want[k]=(int(v['numerator']),int(v['denominator']))
    touched=set(); words=0
    for pn,t in j['panels'].items():
        x=load(t['inputs']); lab=load(t['labels'])
        A=x['A']; b=x['b']; known=x['known']; truth=lab['truth']
        n,m,width=A.shape
        assert t['geometry_count']==n==192 and m==t['m_actual'] and width==t['ambient'] and (A.sum(2)==3).all()
        group_id=x.get('ids',x.get('family_id'))
        assert len(set(group_id.tolist()))==n
        views=t['views']; V=len(views); K=len(ks)
        if t['kind']=='chain':
            assert np.all(np.sum(b[:,0]!=b[:,1],axis=1)==1)
            assert np.array_equal(np.argmax(b[:,0]!=b[:,1],axis=1),lab['first_rhs_equation'])
            assert known.shape==(192,width)
            given=np.broadcast_to(known[:,None,:],(n,V,width))
        else:
            assert known.shape==(n,V,width)
            given=known;b=np.broadcast_to(b[:,None,:],(n,V,m)); truth=np.broadcast_to(truth[:,None,:],(n,V,width))
        assert not (A.astype(bool)&~lab['active'][:,None,:]).any()
        site=A.nonzero()[2].reshape(n,m,3)
        row=np.arange(n)[:,None,None,None]; view=np.arange(V)[None,:,None,None]; kix=np.arange(K)[None,None,:,None]
        for tag,d in j['fits'].items():
            f=d['panels'][pn]; z=load(f['raw'])
            a=z['words']; assert a.shape==(n,V,K,width) and a.dtype==np.uint8 and np.isin(a,[0,1]).all()
            assert z['K'].tolist()==ks and np.array_equal(z['groups'],group_id)
            assert np.all((given[:,:,None,:]<0)|(a==given[:,:,None,:]))
            assert f['captured_K']==ks and f['max_inner_step']==max(ks) and f['one_continuous_state'] and f['reset_count']==0
            assert not f['oracle_used_for_output'] and f['starts_per_board_view']==1
            q=a[row,view,kix,site[:,None,None,:,0]]^a[row,view,kix,site[:,None,None,:,1]]^a[row,view,kix,site[:,None,None,:,2]]
            exact=(q==b[:,:,None,:]).all(3)
            assert np.array_equal(exact,np.all(a==truth[:,:,None,:],axis=3))
            scores={(v,'witness'):exact[:,i]for i,v in enumerate(views)}
            if t['kind']=='chain':
                fi=lab['far_site'][:,None,None,None];f2=lab['far_site'][:,None,None]
                far=np.take_along_axis(a,np.broadcast_to(fi,(n,V,K,1)),axis=3)[...,0]
                yf=np.take_along_axis(truth,np.broadcast_to(f2,(n,V,1)),axis=2)
                scores['both','both_far']=(far==yf).all(1)
                scores['both','both_whole']=exact.all(1)
            fit=f"{d['recipe']['actor']}-n24-long-s{d['recipe']['seed']}-lr1.0-anchored-g8"
            for (v,metric),ts in scores.items():
                for i,k in enumerate(ks):
                    kk=(fit,pn,v,k,metric);touched.add(kk)
                    val=(int(ts[:,i].sum()),n)
                    assert want[kk]==val,(tag,pn,v,k,metric,want[kk],val)
            words+=n*V*K
    assert words==j['expected_outputs']==599040 and touched==set(want)
    expected=j['original_score_csv_sha256']
    assert hashlib.sha256(gzip.decompress((Q/'metrics.csv.gz').read_bytes())).hexdigest()==expected
    print(f'PASS: {words:,} words, {len(touched):,} exact report cells, complete original metric CSV {expected}')
if __name__=='__main__':main()
