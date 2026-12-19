"""Independent fixed DEV board/selector report. Pure NumPy, opens only one exact DEV source."""
import csv,hashlib,io,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
O=HERE/'evidence'
DATA=O/'selected-development-inputs.npz'
LO='471ee4c3861de24c77e26cd6d77ba7e6f809a1ee6b0c133ec833134ffa956c60'
SUBSET='68f58a1a42190b1e1a2ea53856d5259f2b97146e98f168584a1c547185087694'
def need(z,msg):
    if not z:raise ValueError(msg)
def sum_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False)as f:return {k:f[k]for k in f.files}
def put(p,t):
    need(not p.exists(),'protect existing terminal receipt')
    with p.with_suffix('.partial').open('x') as q:q.write(t)
    os.replace(p.with_suffix('.partial'),p)
def nsum(a):return int(np.sum(a))

def qualify():
    c=json.loads((O/'capture-public.json').read_bytes())
    need(c['file_sha']==sum_file(O/'traces.npz') and sum_file(DATA)==SUBSET
         and c['held_opened'] is False and c['raw_projection_sign_check_count_by_block']
         and c['total_pool_calls']==2048 and c['base_control_module_calls']==512 and c['stage']==640,
         'wrong source/identity/compute or held boundary')
    a=load(O/'traces.npz');x=load(DATA)
    need(np.array_equal(a['ids'],x['ids']) and len(set(x['ids']))==32,'not archived predeclared inputs')
    A,b,P,y=(x[k] for k in ('A','b','known','truth'))
    bits=a['bits'];caps=a['K'].tolist();free=P<0
    need(np.array_equal(bits[:,0],a['primary_bits']) and bits.shape==(32,4,10,81) and bits.dtype==np.uint8
         and np.isin(bits,[0,1]).all() and (free.sum(1)==16).all(),'typed physical output and unchanged principal')
    need(((P[:,None,None]<0)|(bits==P[:,None,None])).all(),'pins changing')
    lhs=np.einsum('qmn,qskn->qskm',A.astype(np.int16),bits,dtype=np.int16)%2
    exact=(lhs==b[:,None,None]).all(-1)
    need(np.array_equal(exact,np.all(bits==y[:,None,None],axis=-1)),'literal grade and known unique truth disagree')
    # Deliberately flip a free bit on the correct input row; the unchanged pins still pass.
    j=np.flatnonzero(free[0])[0]; flip=y[0].copy();flip[j]^=1
    need((A[0]@y[0]%2==b[0]).all() and not (A[0]@flip%2==b[0]).all(),'inert or bad witness positive control')
    kmap={k:caps.index(k)for k in (32,64,128)}
    m=a['margin']; mp=a['margin_pre_projection']; pre=a['pre_board_rms'][:,:,list(kmap.values())]
    need(np.allclose(m*pre[...,None],mp,rtol=1e-4,atol=2e-6),'positive projection scale identity')
    need(np.array_equal((m>0)[np.broadcast_to(free[:,None,None],m.shape)],bits[:,:,list(kmap.values())][np.broadcast_to(free[:,None,None],m.shape)]),'native margin reconstruction on free bits')
    need(np.allclose(a['post_board_rms'],1,atol=2e-6,rtol=0),'post projection rms drift')
    labels=('min_normalized_E','max_normalized_E','min_raw_E','max_native_q','min_free_unit_move','max_worst_margin')
    score={k:v for k,v in zip(labels,(-a['energy'],a['energy'],-a['energy_raw'],a['convergence_q'],-a['free_normalized_move'],a['raw_min_conf']),strict=True)}
    r={};M=caps
    def stat(k):
        j=M.index(k); valid=exact[:,:,j]; q=valid.sum(-1); covered=q>0; mixed=covered&(q<4); poss=valid[:,:,None]&~valid[:,None,:]
        d=poss.sum((1,2))
        need(np.array_equal(d,q*(4-q)),'unexpected mixed orientations')
        prev=valid[:,0]; picks={}
        for name,value in score.items():
            v=value[:,:,j];ii=v.argmax(1);here=valid[np.arange(len(ii)),ii];top=v==v.max(1,keepdims=True)
            eff=v[:,:,None]-v[:,None,:]
            wins=((eff>0)&poss).sum((1,2));ties=((eff==0)&poss).sum((1,2));hit=wins+.5*ties
            need((here<=covered).all(),'selector cannot exceed the fixed pool oracle')
            rng=np.random.default_rng(12871113);D=(here.astype(float)-prev)
            ci=np.quantile(D[rng.integers(len(D),size=(4000,len(D)))].mean(1),[.025,.975])*100
            picks[name]=dict(selected=nsum(here),gain_over_first=nsum(here&~prev),loss_from_first=nsum(~here&prev),changed_selected_index=int((ii!=0).sum()),
              tie_cases=nsum(top.sum(1)>1),ties_valid_limit=[nsum((~top|valid).all(1)),nsum((top&valid).any(1))],
              conditional_on_covered=[nsum(here),nsum(covered)],valid_invalid_pair_wins=nsum(wins),
              valid_invalid_pair_ties=nsum(ties),pair_comparisons=nsum(d),pair_auc=float(hit.sum()/d.sum())if d.sum() else None,
              macro_case_auc=float(np.mean(hit[mixed]/d[mixed]))if mixed.any() else None,
              ci95_pp_paired_fixed_fit_geometry_bootstrap=ci.tolist())
        a0,a1=picks[labels[0]],picks[labels[1]]
        need(a0['pair_comparisons']==a1['pair_comparisons'] and
             a0['valid_invalid_pair_wins']+a1['valid_invalid_pair_wins']+a0['valid_invalid_pair_ties']==a0['pair_comparisons'],
             'energy direction controls not complementary')
        bit_u=[len(set(map(bytes,x))) for x in bits[:,:,j]]
        return dict(first=nsum(prev),covered=nsum(covered),empty=nsum(~covered),mixed=nsum(mixed),all_four_valid=nsum(q==4),
                    before_pool_random_expectation=float(q.sum()/4),unique_words_distribution=np.bincount(bit_u,minlength=5).tolist(),
                    eligible_rank=bool(mixed.sum()>=6),sharpness_pre_board_rms_percentiles=np.percentile(a['pre_board_rms'][:,:,j],[0,50,100]).tolist(),selectors=picks)
    for k in kmap:r[str(k)]=stat(k)
    x0=exact[:,0]; loss=x0[:,:-1]&~x0[:,1:]; repairs=~x0[:,:-1]&x0[:,1:]
    de=a['energy'][:,0,1:]-a['energy'][:,0,:-1]; dEr=a['energy_raw'][:,0,1:]-a['energy_raw'][:,0,:-1]
    rz=np.any(x0,axis=1); firsts=np.argmax(x0,axis=1)
    cos=np.corrcoef(np.stack([a[key][:,:,M.index(128)].ravel()for key in ('energy','energy_raw','convergence_q','free_normalized_move','raw_min_conf')]))
    p_scale=np.asarray(c['raw_projection_sign_check_count_by_block'])
    out=dict(registered_scope='one Linux fit seed29 step640, existing random DEV only; rank effects are conditional on fixed pool, not training or generalization',
             geometry_count=32,visibility='8/24 active variables observed; 16 free',primary_diagnostic_k=128,other_diagnostic_K=[32,64],
             model_receipt_sha=c['original_capture_sha'],raw_sha=sum_file(O/'traces.npz'),proof_source_sha='269aadd148fb286f2a56ad00f0be44745457f2f32fa7a3e1c4314cc3db1851ba',
             panel_sha=LO,caps=M,one_start=x0.sum(0).tolist(),one_start_ever_visited=nsum(rz),
             first_observed_return_counts=np.bincount(firsts[rz],minlength=len(M)).tolist(),no_observed_correct=nsum(~rz),
             loss=loss.sum(0).tolist(),repair=repairs.sum(0).tolist(),
             loss_despite_native_normalized_E_drop=nsum(loss&(de<0)),
             repair_despite_native_normalized_E_increase=nsum(repairs&(de>0)),
             first_path_E_norm_vs_raw_direction_disagreements=nsum(np.sign(de)!=np.sign(dEr)),
             one_start_energy_changes_norm=[nsum(de<0),nsum(de==0),nsum(de>0)],
             projection_free_near_tie_signs=nsum(p_scale[:,1]),projection_free_stable_signs=nsum(p_scale[:,2]),
             max_normalization_positive_scale_abs_residual=float(np.max(np.abs(m*pre[...,None]-mp))),
             pair_energy_mixed_pool_regression_controls=['minimum vs maximum fixed selector complement to all normalized-valid pairs including ties',
              'any valid output above original fixed choice is bounded by the checker-only fixed-pool oracle',
              'flipping actual free bit in valid positive witness causes exact rejection despite valid fixed pins'],
             correlations_comparator_order=['E normalized','E raw','native q','unit free motion','worst confidence'],
             pearson_k128_pool_candidates=[[float(v)if np.isfinite(v)else None for v in row]for row in cos],by_k=r)
    return out
def equal(x,y):
    if isinstance(x,dict): return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list): return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y,strict=True))
    if isinstance(x,float): return bool(np.isclose(x,y,rtol=1e-12,atol=1e-12))
    return x==y

if __name__=='__main__':
    r=qualify()
    old=json.loads((O/'native-exact-cold.json').read_bytes())
    need(equal(r,old),'reference numbers or receipt provenance differ')
    print(json.dumps({'cases':r['geometry_count'],'real_words':1280,'visits':r['caps'],
      'K128_pool':{k:r['by_k']['128'][k] for k in ('first','covered','empty','mixed')},
      'K128_energy':r['by_k']['128']['selectors']['min_normalized_E']['selected'],
      'loss_with_decreased_normalized_E':r['loss_despite_native_normalized_E_drop']},sort_keys=True))
