"""Independent scalar replay of the finite K1 disconnected-scale readback."""
from pathlib import Path
import math,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'artifacts/E11/wider-H12-H24-H64/matched-cut-next'
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
READ=lambda p:json.loads(p.read_bytes())
def diff(p):
    u,v=p
    count=[0]*len(u[0]); either=0;n=0;f=0
    for a,b in zip(u,v,strict=True):
        any_one=False
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            compare=abs(y-x)>0.0001+0.00001*max(abs(x),abs(y))
            count[i]+=compare; any_one|=compare
            n+=compare;f+=(x>0)!=(y>0)
        either+=any_one
    return n,either,count,f
def main():
 proof=D/'normalization-K1-cold-source.json'; q=READ(proof);raw=D/'normalization-R1-raw.npz'
 assert H(raw)==q['raw'] and H(D/'normalization-plan.json')==q['plan'] and q['native_K1_only']
 ratios=[];result={};total=0
 with np.load(raw,allow_pickle=False) as z:
  for k,o in q['all'].items():
   h,model,s=k.split(':');result[k]={}
   for mode,e in o['overlays'].items():
    f=k+':'+mode+':' 
    b=z[f+'detached_native'].astype(float)
    assert b.shape==(64,2,int(h)//2)
    a0,a1=b[:,0].tolist(),b[:,1].tolist()
    o0=diff((a0,a1)); v=e['actual_native_numeric_threshold']
    assert o0[:3]==(v['variable_readouts'],v['geometry_with_any'],v['per_position_counts'])
    assert o0[3]==e['actual_sign_flip']['variable_readouts']
    total+=int(b[:,0].size)
    got=dict(actual_numeric_cases=o0[1],any_sign_changes=o0[3])
    if model!='strm':
        p=z[f+'detached_before_projection'].astype(float)
        d0=z[f+'denom_base'].astype(float);d1=z[f+'denom_edit'].astype(float)
        assert np.isfinite(d0).all() and (d0>0).all() and (d1>0).all()
        before=diff((p[:,0].tolist(),p[:,1].tolist()))
        scalar_rescale=[];max_error=0.
        for i,(u,v,x,y) in enumerate(zip(a0,a1,d0.tolist(),d1.tolist(),strict=True)):
            n=[a*x/y for a in u];re=[a/x for a in p[i,1].tolist()]
            max_error=max(max_error,max(abs(c-d) for c,d in zip(n,v,strict=True)))
            scalar_rescale.append(re)
        equal=diff((a0,scalar_rescale))
        assert before[0]==e['pre_numeric_threshold']['variable_readouts'] and equal[0]==e['same_unedited_board_scale_numeric_threshold']['variable_readouts']
        assert math.isclose(max_error,e['max_abs_error_linear_scale_prediction'],abs_tol=1e-12)
        a=z[f+'preprojected_u_right_max_by_variable']
        assert float(np.max(a))==e['max_abs_preprojected_latent_delta']
        got.update(preprojected_case_count=before[1],locked_to_unedited_scale_case_count=equal[1],
                   max_abs_predicted_ratio_error=max_error,max_abs_preproj_right_latent_delta=float(a.max()))
    result[k][mode]=got
 doc=dict(exact_original_source=H(proof),exact_cold_script=H(Path(__file__)),individually_checked_distal_margin_pairs=total,
          all=result,labels_not_used_in_comparison=True,never_extends_past_K1=True)
 p=D/'normalization-K1-independent-proof.json'
 with p.open('x') as out:json.dump(doc,out,allow_nan=False,sort_keys=True);out.write('\n')
 print('Independent scale counts replayed',H(p),total,p.stat().st_size)
if __name__=='__main__':main()
