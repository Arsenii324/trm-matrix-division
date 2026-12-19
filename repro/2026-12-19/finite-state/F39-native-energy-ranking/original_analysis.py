"""Existing frozen F38 predictions only. Host-independent exact NumPy analysis."""
from pathlib import Path
from io import BytesIO
import hashlib,json,os,time,zipfile
import numpy as np
D=Path(__file__).resolve().parent
SOURCE=D/'F38-held-confirmation-replay.zip'
S='b15c6912a4ae09c332b0c7d26499026a275e8609686419f36854bf4cc06b3d10'
LOCK='43d5b6bd2fdff547179bcfd74a98d25ad94f58fb27b32f823b479b930b16957b'
GRADE='efa740543712b4ad39fb99f5ba673f6f9b19baa2754e037b68f854f75496abd8'
H=lambda b:hashlib.sha256(b).hexdigest()
SEEDS=(29,53); ARMS=('short_spread_K8','long_endpoint_K8','long_spread_K8')
CAPS=(4,8,16,32,64)
R='held/observations/'
def interval(x):
    # Each entire literal family is one block, 8 members never resampled separately.
    fam=x.reshape(x.shape[0],-1).mean(1)
    rng=np.random.default_rng(20261219101040)
    ix=rng.integers(len(fam),size=(2048,len(fam)))
    return (np.quantile(fam[ix].mean(1),[.025,.975])*100).tolist()

def difference(g,e):
    p=g[:,None]&~g[None,:]
    d=e[:,None]-e[None,:]
    return (p&(d<0)).sum((0,1)),(p&(d>0)).sum((0,1)),(p&(d==0)).sum((0,1))

def metric(e,b,y,ids):
    n=len(ids); v=(b==y).all(-1); spots=v.shape[0]
    assert v.shape==(spots,n,4,2) and e.shape==v.shape and np.isfinite(e).all()
    # Candidate rows strictly earlier depth take ties only by the native equality rule.
    native=e.argmin(0)
    pick=np.take_along_axis(v,native[None],axis=0)[0]
    last=v[-1]; cover=v.any(0); always=v.all(0); mixed=cover&~always
    chance=v.mean(0)
    pos,neg,tie=difference(v,e)
    total=pos+neg+tie
    assert np.array_equal(mixed,total>0)
    # Deliberately truth-informed +/− controls only test sensitivity of the metric, never results.
    a,wrong,both=difference(v,-v.astype(np.int8)); c,rev,t2=difference(v,v.astype(np.int8))
    assert np.array_equal(a,total) and np.array_equal(rev,total) and not any(a.any() for a in (wrong,both,c,t2))
    age_only=np.empty_like(chance)
    for k in range(4):
        fold=ids%4==k
        assert fold.any() and (~fold).any()
        q=np.bincount(native[~fold].reshape(-1),minlength=spots)/np.count_nonzero(~fold)/8
        assert np.isclose(q.sum(),1)
        age_only[fold]=(v[:,fold]*q[:,None,None,None]).sum(0)
    before=b[:,:,0]; after=b[:,:,3]
    assert np.array_equal(before,after),'future-only changed a candidate, invalid rank-isolation'
    chosen=np.take_along_axis(b,native[None,...,None],axis=0)[0]
    bf=chosen[:,0]; af=chosen[:,3]
    mc=int(mixed.sum())
    case_auc=(pos[mixed]+.5*tie[mixed])/total[mixed] if mc else np.empty(0)
    pref=pos.sum()+.5*tie.sum()
    return dict(n_geometry=n,proposals=spots,all_input_start_variant=n*8,
       coverage=int(cover.sum()),all_legal=int(always.sum()),all_illegal=int((~cover).sum()),
       mixed=mc,last=int(last.sum()),native=int(pick.sum()),native_count_on_mixed=int(pick[mixed].sum()),
       uniform_expected=float(chance.sum()),uniform_expected_on_mixed=float(chance[mixed].sum()),
       age_counted_other_three_folds_expected=float(age_only.sum()),
       age_counted_other_three_folds_expected_on_mixed=float(age_only[mixed].sum()),
       pair_legal_strictly_preferred=int(pos.sum()),pair_illegal_strictly_preferred=int(neg.sum()),pair_ties=int(tie.sum()),
       AUC_pairs_weighted=(float(pref/total.sum()) if mc else None),AUC_case_weighted=(float(case_auc.mean()) if mc else None),
       actual_age_hist=list(map(int,np.bincount(native.ravel(),minlength=spots))),
       native_minus_last_pp_CI95=interval(pick.astype(float)-last),
       native_minus_held_crossfold_age_only_pp_CI95=interval(pick.astype(float)-age_only),
       pure_future_suffix_same_proposals_count=n*2, future_selected_time_changes=int((native[:,0]!=native[:,3]).sum()),
       future_selected_prefix_changes=int((bf!=af).any(-1).sum()),
       future_selected_endpoint_changes=int((bf[...,-1]!=af[...,-1]).sum()),
       future_selected_full_validity_changes=int((pick[:,0]!=pick[:,3]).sum()))
def main():
 t0=time.process_time();w0=time.monotonic()
 assert H(SOURCE.read_bytes())==S
 with zipfile.ZipFile(SOURCE) as z:
    g=lambda key:json.loads(z.read(key))
    load=lambda key:np.load(BytesIO(z.read(key)),allow_pickle=False)
    assert H(z.read(R+'independent-cold-proof.json'))==GRADE and z.testzip() is None
    proof=g(R+'independent-cold-proof.json')
    with load('held/inputs.npz') as t:
       y,cell=(t[k] for k in ('y','cells'))
    assert y.shape==(384,4,2,65) and cell.shape==(384,7)
    out={}
    for s in SEEDS:
       out[str(s)]={}
       for a in ARMS:
          k=f'{s}-{a}';t=g(R+k+'.json');p=R+k+'.npz'
          assert t['raw']==H(z.read(p)),k
          with load(p) as q:
             E=np.stack([q[f'energy_{i}'] for i in CAPS]);V=np.stack([q[f'boards_{i}'] for i in CAPS])
          cells={}; out[str(s)][a]=cells
          for j,phase,qs in [(1,'early',(19,31)),(2,'late',(43,59))]:
             for taskid,task in enumerate(('RESET','PARITY')):
                for h in qs:
                   ids=np.where((cell[:,0]==taskid)&(cell[:,j]==h))[0]
                   assert len(ids)==96
                   for cap in (32,64):
                      n=CAPS.index(cap)+1
                      label=f'{phase}:{cap}:{task}:{h}'
                      d=metric(E[:n,ids],V[:n,ids,:,:,1:h+1],y[ids,:,:,1:h+1],ids)
                      ref=proof['held_frequency'][str(s)][a]['summary'][label]['all_counts']
                      assert (d['last'],d['native'],d['coverage'])==(ref['full'],ref['minE_full'],ref['oracle_full'])
                      cells[label]=d
 receipt=json.loads((D/'admission-for-analysis.json').read_text())
 msg=dict(scope='retrospective of frozen Mac outputs; no fit or new scorer model or unseen-test claim; source full normalized whole input energy',
          locked_diagnostic=LOCK,exact_input=H(SOURCE.read_bytes()),original_cold=GRADE,primary=32,secondary=64,actual_snapshots=CAPS,
          test_unit='96 geometries per task and query, each two starts times four variants; H mutually measured, training seeds fixed',zero_W_temporary_writes=True,
          readback_all_identical_to_original_legacy_cold_for_last_oracle_native=True,
          sensitivity_controls_passed_every_cell=True,sustain=receipt,cpu_seconds=time.process_time()-t0,wall_seconds=time.monotonic()-w0,
          analyzer_sha=H(Path(__file__).read_bytes()),all=out)
 p=D/'F39-native-energy-ranking-physical-cloud.json'
 with p.open('x') as q:json.dump(msg,q,sort_keys=True,allow_nan=False);q.write('\n');q.flush();os.fsync(q.fileno())
 print('F39 retired grade',p.stat().st_size,H(p.read_bytes()),msg['cpu_seconds'],msg['wall_seconds'],flush=True)
 for s in ('29','53'):
    a=out[s]['long_endpoint_K8']
    for task in ('RESET','PARITY'):
        for Hh in (43,59):
            d=a[f'late:32:{task}:{Hh}'];print(s,task,Hh,{k:d[k] for k in (
             'coverage','all_legal','last','native','mixed','native_count_on_mixed','uniform_expected_on_mixed',
             'age_counted_other_three_folds_expected_on_mixed','pair_legal_strictly_preferred',
             'pair_illegal_strictly_preferred','pair_ties','AUC_case_weighted','actual_age_hist',
             'future_selected_time_changes','future_selected_prefix_changes','future_selected_endpoint_changes','future_selected_full_validity_changes')})
if __name__=='__main__':main()
