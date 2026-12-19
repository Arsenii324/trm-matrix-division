"""Original bounded actor call from the archived preview.

This source excerpt records the native operator and bindings. It is not a CLI;
use verify.py to regrade the saved words without private stage/weight files.
The original file SHA-256 is available in evidence/protocol.json.
"""
def numeric(out):
    import torch
    import fit_native as f
    import grade_dev as g
    import emit_held as e
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert e.CAPS==caps
    m,fit,weight,age=g.load(S)
    assert fit['actor']=='strm' and fit['seed']==29 and age==1280
    with patch.object(f.t.net,'unpack',f.t.unpack),patch.object(f.t.net.RawRows,'bind',f.t.bind):
      for h in HH:
        p=out/f'H{h}-model-input.npz'; q=out/f'H{h}-input-proof.json'
        assert z(p)==b.read(q)['model_sha']
        A,R,P,ids=e.input_only(p,dict(n_active=2*h+1,m_actual=h,ambient=N,kind='chain',views=['base','first-rhs-flip']))
        y,clock,direct=e.frozen_emit(m,'strm',29,h,A,R,P,0,caps)
        raw=out/f'H{h}-raw-returns.npz';b.savez(raw,words=y,K=np.array(caps),family_id=ids)
        b.put(out/f'H{h}-raw-proof.json',dict(stage=z(S),weight=weight,locked_input=z(q),raw=z(raw),
           no_train_or_choice=True,fit_seed=29,n_chains=1,updates=160,clock=clock,direct_prefix=direct))
        print('ACTUAL PREVIEW',h,z(raw),[row['wall_s'] for row in clock],flush=True)
