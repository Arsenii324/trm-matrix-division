#!/usr/bin/env python3
"""Cold verification of the released historical STRM preview, not a training run."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
HS=(12,24,36)
KS=(1,2,4,8,12,16,24,32,48,64,96,128,160)
Q,N=96,81
def check(ok,why):
    if not ok: raise ValueError(why)
def digest(b):return hashlib.sha256(b).hexdigest()
def load(h,name,files):
    key=f'evidence/H{h}-{name}.npz'
    body=(P/key).read_bytes()
    check(digest(body)==files[key]['sha256'],'archive file digest: '+key)
    with np.load(io.BytesIO(body),allow_pickle=False) as t:return dict(t)
def get(name,files):
    b=(P/name).read_bytes()
    check(digest(b)==files[name]['sha256'],'metadata digest: '+name)
    return json.loads(b)
def run():
    man=json.loads((P/'MANIFEST.json').read_bytes())
    files=man['files']
    exp=get('evidence/preview-results.json',files)
    brief=get('evidence/protocol.json',files)
    check(exp['prelock']==brief['historical_private_prelock_sha256'] and brief['optimizer_updates']==1280
          and brief['seed']==29 and brief['width']==N and tuple(brief['K'])==KS, 'wrong frozen intervention')
    rows=[]; total=0
    for h in HS:
        im=load(h,'model-input',files); gr=load(h,'grade-only',files); raw=load(h,'raw-returns',files)
        rec=get(f'evidence/H{h}-raw-proof.json',files)
        inp=get(f'evidence/H{h}-input-proof.json',files)
        check(rec['no_train_or_choice'] and rec['n_chains']==1 and rec['updates']==160 and
              rec['fit_seed']==29 and rec['stage']==brief['source_stage_sha256'] and
              rec['weight']==brief['frozen_weight_sha256'] and rec['locked_input']==files[f'evidence/H{h}-input-proof.json']['sha256']
              and rec['raw']==files[f'evidence/H{h}-raw-returns.npz']['sha256']
              and inp['model_sha']==files[f'evidence/H{h}-model-input.npz']['sha256']
              and inp['grade_sha']==files[f'evidence/H{h}-grade-only.npz']['sha256'], 'source/return binding')
        check(set(im)=={'A','b','known','family_id'} and
              set(gr)=={'truth','target_site','first_rhs_equation','family_id'} and set(raw)=={'words','K','family_id'},
              'data roles mixed')
        a,b,p=map(im.get,('A','b','known'))
        y,k=map(raw.get,('words','K'))
        truth,order,root=map(gr.get,('truth','target_site','first_rhs_equation'))
        ids=im['family_id']
        check(len(set(ids.tolist()))==Q and np.array_equal(ids,gr['family_id']) and np.array_equal(ids,raw['family_id'])
              and digest(ids.tobytes())==inp['named_geometry_ids_sha'],'mismatched or duplicated geometry')
        check((a.shape,b.shape,p.shape,y.shape,truth.shape,order.shape,root.shape)==
              ((Q,h,N),(Q,2,h),(Q,N),(Q,2,len(KS),N),(Q,2,N),(Q,h),(Q,)) and tuple(k)==KS,
              'wrong physical span')
        check(all((z<=1).all() and (z>=0).all() for z in (a,b,y,truth)) and np.isin(p,(-1,0,1)).all()
              and (a.sum(-1)==3).all() and (a.sum(1)[p>=0]<=1).all(),'not a fixed anchored fixture')
        sites=np.nonzero(a)[-1].reshape(Q,h,3)
        forced=np.tile(p[:,None,:],(1,2,1))
        for i in range(Q):
            seen=set()
            for j,u in enumerate(order[i]):
                listed=[r for r,g in enumerate(sites[i]) if r not in seen and u in g
                        and (forced[i,0,g]<0).sum()==1]
                check(len(listed)==1 and (j!=0 or listed[0]==root[i]),'bad chronology in archived input')
                r=listed[0]; seen.add(r); x,w=[v for v in sites[i,r] if v!=u]
                forced[i,:,u]=b[i,:,r]^forced[i,:,x]^forced[i,:,w]
            check(np.array_equal(np.flatnonzero(b[i,0]!=b[i,1]),[root[i]]) and len(seen)==h,
                  'not one first-RHS edit')
        check(np.array_equal(forced,truth) and np.array_equal(truth[:,0]!=truth[:,1],p<0),'stored truth mismatch')
        check(((p[:,None,None]<0)|(y==p[:,None,None])).all(),'known coordinate changed')
        tri=np.take_along_axis(y[:,:,:,None,:],sites[:,None,None,:,:],axis=-1)
        full=(np.bitwise_xor.reduce(tri,axis=-1)==b[:,:,None,:]).all(-1).all(1)
        dist=np.take_along_axis(y==forced[:,:,None,:],order[:,None,None,:],axis=-1).all(1)
        far=dist[:,:,-1]
        r=exp['results'][str(h)]
        check(np.array_equal(full,dist.all(-1)) and r['whole']==full.sum(0).tolist() and r['far']==far.sum(0).tolist()
              and r['hits_by_K_and_distance']==dist.sum(0).tolist() and
              r['full_lost_at_next']==(full[:,:-1]&~full[:,1:]).sum(0).tolist() and
              r['full_gained_at_next']==(~full[:,:-1]&full[:,1:]).sum(0).tolist() and
              r['ever_at_recorded_visit']==int(full.any(1).sum()),'reported numbers disagree with archived words')
        rows.extend((h,int(step),Q,int(full[:,j].sum()),int(far[:,j].sum()),int(dist[:,j,0].sum()))
                    for j,step in enumerate(k))
        total+=int(y.shape[0]*y.shape[1]*y.shape[2])
    s=io.StringIO(newline='');w=csv.writer(s,lineterminator='\n')
    w.writerow(('H','physical_updates','paired_geometries','both_full','both_far','both_depth_1'))
    w.writerows(rows)
    check(total==exp['boards_checked']==7488 and len(rows)==39,'wrong complete proof denominator')
    check((P/'steps.csv').read_bytes()==s.getvalue().encode(),'public table differs')
    print(json.dumps({'binary_witnesses':total,'csv_rows':len(rows),'Q_per_length':Q,'H':list(HS),
                      'final_near':[p[-1] for p in rows if p[1]==160]},sort_keys=True))
if __name__=='__main__':run()
