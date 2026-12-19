#!/usr/bin/env python3
"""Regrade only this fixed past TRAIN/DEV observer. No inference, generation or training."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

D = Path(__file__).parent
AGES = (160, 320, 640, 1280)
MS = (36, 42, 48)
CAPS = (8, 16, 24, 28, 32, 36, 48, 64, 96, 128)
VIEWS = ('none', 'one-third', 'two-thirds')
COLS = ('G', 'updates', 'role', 'm', 'given', 'K', 'cases', 'whole', 'clauses_hit',
        'clauses_total', 'free_hits', 'free_total')


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    manifests = json.loads((D / 'SHA256-MANIFEST.json').read_text())
    for key, desc in manifests.items():
        p = D / key
        need(not p.is_symlink() and p.stat().st_size == desc['bytes'] and sha(p) == desc['sha256'], key)
    observed = {}
    for role in ('train', 'dev'):
        for m in MS:
            with np.load(D / f'inputs/{role}-m{m}.npz', allow_pickle=False) as dat:
                need(set(dat.files) == {'A', 'b', 'truth', 'known', 'active', 'ids'}, 'fixed fixture fields')
                x = {name: dat[name] for name in dat.files}
            A, b, y, known, active, ids = (x[k] for k in ('A','b','truth','known','active','ids'))
            need(A.shape == (48,m,81) and A.dtype == np.uint8 and np.all(A<=1)
                 and np.all(A.sum(2)==3) and np.all((A==0)|active[:,None,:]), 'incidence shape')
            need(b.shape == (48,m) and y.shape == (48,81) and b.dtype==y.dtype==np.uint8
                 and np.all(b<=1) and np.all(y<=1), 'binary labels')
            need(active.shape==(48,81) and active.dtype==bool and np.all(active.sum(1)==24), 'active count')
            need(known.shape==(48,3,81) and known.dtype==np.int8 and np.all(np.isin(known,(-1,0,1)))
                 and np.all(((known>=0)&active[:,None,:]).sum(2)==(0,8,16))
                 and np.all((known>=0)|active[:,None,:]) and np.all((known<0)|(known==y[:,None,:])), 'given bits')
            need(ids.shape==(48,) and ids.dtype==np.dtype('S64') and len(set(ids))==48, 'fixed IDs')
            ii = A.nonzero()[2].reshape(48,m,3)
            rows=np.arange(48)[:,None]
            need(np.array_equal(y[rows,ii[:,:,0]]^y[rows,ii[:,:,1]]^y[rows,ii[:,:,2]],b),'reference obeys equations')
            observed[(role,m)]=(ids,ii,b,y,known)
    out=[]
    for G in (8,16):
        for age in AGES:
            for role in ('train','dev'):
                with np.load(D / f'raw/g{G}-i{age}-{role}.npz', allow_pickle=False) as raw:
                    for m in MS:
                        ids,ii,b,y,known=observed[(role,m)]
                        need(np.array_equal(raw[f'm{m}--ids'],ids) and np.array_equal(raw[f'm{m}--caps'],CAPS),'order/geometry')
                        for v,view in enumerate(VIEWS):
                            k=f'm{m}--{view}-'
                            packed=raw[k+'packed_boards']; need(packed.shape==(48,10,11) and packed.dtype==np.uint8 and np.all((packed[:,:,-1]&254)==0), 'packed shape/padding')
                            board=np.unpackbits(packed,axis=-1,bitorder='little',count=81)
                            kv=known[:,v,None,:]
                            need(np.all((kv<0)|(kv==board)), 'model output must retain givens')
                            p0,p1,p2=(board[np.arange(48)[:,None,None],np.arange(10)[None,:,None],ii[:,None,:,u]] for u in range(3))
                            hits=(p0^p1^p2)==b[:,None,:]
                            whole=hits.all(2); free=kv<0; fb=((board==y[:,None,:])&free).sum(2)
                            need(np.array_equal(whole,(board==y[:,None,:]).all(2)) and np.array_equal(whole,raw[k+'exact'])
                                 and np.array_equal(hits.sum(2),raw[k+'sample_clause_counts']) and np.array_equal(fb,raw[k+'sample_free_counts']), 'literal grader / stored disagreement')
                            for i,K in enumerate(CAPS):
                                out.append([G,age,role,m,8*v,K,48,int(whole[:,i].sum()),int(hits[:,i].sum()),48*m,int(fb[:,i].sum()),int(free.sum())])
    with (D/'counts.csv').open(newline='') as f:
        r=csv.reader(f); need(tuple(next(r))==COLS,'stored column contract'); rows=list(r)
    need(rows==[[str(x) for x in row] for row in out], 'published totals disagree')
    need(len(out)==1440 and sum(x[6] for x in out)==69120, 'scope drift')
    print('PASS: 69,120 existing recorded words / 1,440 metric rows; no model executed')


if __name__ == '__main__':
    check()
