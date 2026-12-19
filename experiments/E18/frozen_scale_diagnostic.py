"""E18 companion: evaluation-only scale/conditioning diagnostic, *development ONLY*."""
import argparse,fcntl,sys
from unittest.mock import patch
import numpy as np
import torch
import train as t
from bench_bank import check,put,read,sha,savez
# Five step scales distinguish gradients too small from unstable moves; leave all E11-W views sealed.
LEVELS=(.25,.5,1.,1.5,2.)
def run(a):
    assert a in t.MODELS
    torch.set_num_threads(1)
    target=t.OUT/'frozen-dev-diag'/a
    target.mkdir(parents=True,exist_ok=True)
    receipt=target/'complete.json'
    if receipt.exists():
        r=read(receipt)
        assert all(sha(target/k)==v['raw_sha'] for k,v in r['measure'].items())
        raise SystemExit('diagnostic intact and already completed; refusing duplicate')
    with (target/'native-lease').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        x=t.role('dev')
        out={}
        with patch.object(t.net,'unpack',t.unpack),patch.object(t.net.RawRows,'bind',t.bind):
            for profile in ('reach','alternate'):
                m,w=t.init_actor(a,11,profile)
                # 'pairs alternate' changes alpha only. Avoid duplicate overlapping physical alphas.
                if a=='pairs' and profile=='alternate':continue
                for factor in (LEVELS if a!='strm' else (1.,)):
                    for H,d in x.items():
                        # Only dev, fixed zero-noise single candidate followed across all eight output depths.
                        r,elapsed=t.trace(m,a,d,11,H,profile,factor)
                        name=f'{profile}-m{factor:g}-H{H}.npz'
                        p=target/name;savez(p,bits=r,ids=d['ids'],caps=np.asarray(t.CAPS))
                        out[name]=dict(raw_sha=sha(p),source_weights=w,physics=elapsed,**t.grading(d,r,H))
                        print(a,profile,H,factor,round(elapsed['cpu_s'],5),
                              out[name]['both_whole'],out[name]['both_far'],flush=True)
        put(receipt,dict(protocol='FROZEN-PARENT step scale / graph-rate / energy species normalization; dev only',
                         src=sha(__import__('pathlib').Path(__file__)),measures_units='unique paired geometries, same Gaussian tape',
                         registration=sha(t.OUT/'data/registration.json'),stack=t.stack_info(),measure=out))
        print('sealed',a,sha(receipt),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor',choices=t.MODELS)
    run(p.parse_args().actor)
