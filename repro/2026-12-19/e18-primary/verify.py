#!/usr/bin/env python3
"""Check the closed E18 release inputs, receipts and recorded numerical words."""
import argparse
import csv
import hashlib
import importlib.util
from itertools import product
import json
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
E = HERE / 'evidence'
LENGTHS = (12, 24, 64)
SEEDS = (11, 29, 53)
KINDS = ('frozen', 'tuned')
MODELS = ('strm', 'attention', 'pairs')
CAPS = (8, 16, 24, 32, 48, 64, 96, 128)
S = '4010312392fcff94fc7127c455155c15ba1a31c8805593dea4d5eed3f1abe638'

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def read_csv(p):
    with p.open(newline='') as inp:
        return list(csv.DictReader(inp))

def n0(h,m,k,s,step):
    return h,m,k,str(s),step

def counts_table():
    out = {}
    for z in read_csv(E/'cold-held-curves.csv'):
        k=n0(int(z['H']),z['method'],z['policy'],z['seed'],int(z['K']))
        check(k not in out, 'duplicate grade row')
        out[k]=tuple(int(z[s]) for s in ('paired_n','both_full_n','both_far_n'))
    roster={n0(h,m,k,s,a) for h,m,k,s,a in product(LENGTHS,MODELS,KINDS,(*SEEDS,'pooled-fixed-seeds'),CAPS)}
    check(set(out)==roster, 'grade table incomplete')
    return out

def custody():
    manifest = read(HERE / 'MANIFEST.json')
    files = manifest['exact_leaves']
    check(manifest['selector_sha256']==S and len(files)==156 and set(files)==
          {p.relative_to(E).as_posix() for p in E.rglob('*') if p.is_file()}, 'unexpected or missing release leaf')
    def require(name, expected):
        check(files[name]['sha256']==expected, f'broken {name} attachment')
    for n,r in files.items():
        p=PurePosixPath(n)
        check(not p.is_absolute() and '..' not in p.parts, 'unsafe release name')
        f=E/n
        check(not f.is_symlink() and f.resolve().is_relative_to(E) and
              f.stat().st_size==r['bytes'] and sha(f.read_bytes())==r['sha256'], f'invalid {n}')
    sel=read(E/'selection.json'); require('selection.json',S)
    rel=read(E/'data/held-receipt.json')
    cold=read(E/'cold-held-proof.json')
    named=read(E/'cold-held-named-split-recheck.json')
    check(sel['no_held_inputs_before_choices'] is True and S==rel['selector_sha']==cold['selector_sha']==named['selection_sha']
          and cold['registration_sha']==rel['registration']==sel['registration'], 'fitted choices and recorded data not paired')
    require('data/registration.json',sel['registration'])
    require('data/held-receipt.json',cold['held_release_sha'])
    require('original-parents.json',sel['frozen_parents'])
    par=read(E/'original-parents.json')
    for v in sel['terminal_dev_receipts'].values():
        require(v['path'],v['sha'])
    t=sel['time_comparison_book'];require(t['receipt_path'],t['sha'])
    check(t['sha']==cold['frozen_timing_receipt_sha'] and (cold['actors_files'],cold['independently_graded_witnesses'])==(54,165888),
          'historic independent result not paired')
    for h in LENGTHS:
        require(f'data/held-H{h}.npz',rel['manifest'][str(h)]['sha'])
    for s in SEEDS:
        n=f'held/done-s{s}.json'; require(n,cold['done_seed_sha'][str(s)])
        r=read(E/n)
        check(r['selection_sha']==S and r['one_cpu'] and r['no_grade_from_inference'], 'not the original archived producer')
        for k,m,h in product(KINDS,MODELS,LENGTHS):
            leaf=f'{k}-{m}-s{s}-H{h}'; path=f'held/{leaf}.json'
            require(path,r['actors'][leaf+'.json'])
            a=read(E/path); require(f'held/{leaf}.npz',a['raw_sha'])
            check((a['model'],a['method'],a['seed'],a['H'],a['selection_sha'])==(k,m,s,h,S),'trace not in selected cell')
            fit=sel['fit_choices'][m]
            x=('reach',1.0,par[f'{m}-{s}']['sha']) if k=='frozen' else (fit['profile'],fit['alpha_multiplier'],fit['weights'][str(s)]['sha'])
            check((a['profile'],a['alpha_multiplier'],a['weights_sha'])==x,'wrong source identity')
    q=counts_table()
    before=HERE.parent/'e18-pinned/held-pooled.csv'
    check(sha(before.read_bytes())==manifest['parent_pooled_table_sha256'],'published summary changed')
    seen=set()
    for z in read_csv(before):
        h,m,k,step=int(z['H']),z['method'],z['policy'],int(z['K'])
        key=n0(h,m,k,'pooled-fixed-seeds',step)
        counts=tuple(int(z[f]) for f in ('paired_n','both_full_n','both_far_n'))
        contributors=[q[n0(h,m,k,s,step)] for s in SEEDS]
        check(key not in seen and counts==q[key]==tuple(map(sum,zip(*contributors,strict=True))), 'already-public pooled count differs')
        seen.add(key)
    check(len(seen)==144,'public aggregate roster incomplete')
    return manifest,q

def regrade(manifest,q):
    # Reuse the originally sealed finite-path checker rather than copying the
    # training pipeline, checkpoint loader or its private local inputs.
    p=REPO/'experiments/E18/cold_held.py'
    check(sha(p.read_bytes())==manifest['existing_public_score_primitive_sha256'],'wrong original cold checker')
    spec=importlib.util.spec_from_file_location('e18_public_score_primitives',p)
    v=importlib.util.module_from_spec(spec);sys.dont_write_bytecode=True;spec.loader.exec_module(v)
    check(v.CAPS==CAPS and v.LENGTHS==LENGTHS and v.N_PAIRS==192,'fixed raw tensor shape changed')
    starts={}; traces=witnesses=0
    for h in LENGTHS:
        n=f'data/held-H{h}.npz'
        a=v.load_npz(E/n,manifest['exact_leaves'][n]['sha256'],v.INPUT_KEYS)
        sites,labels=v.qualify(a,h,192,f'held H{h}')
        for k,m,s in product(KINDS,MODELS,SEEDS):
            name=f'{k}-{m}-s{s}-H{h}'
            r=read(E/f'held/{name}.json')
            v.verify_clock(r,k,m,s,h,starts)
            raw=v.load_npz(E/f'held/{name}.npz',r['raw_sha'],v.RAW_KEYS)
            o=v.cell(a,sites,labels,raw,CAPS,name)
            rows=zip(o['whole'].sum(0).tolist(),o['far'].sum(0).tolist(),strict=True)
            for step,(full,far) in zip(CAPS,rows,strict=True):
                check(q[n0(h,m,k,s,step)]==(192,full,far),f'different archived {name} cap {step}')
            traces+=1
            shape=raw['bits'].shape
            witnesses+=shape[0]*shape[1]*shape[2]
    check((traces,witnesses)==(54,165888),'wrong paired trace denominator')
    return {'regraded_actor_traces':traces,'regraded_witnesses':witnesses}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--custody-only',action='store_true',help='check file identities and printed counts without importing NumPy')
    a=p.parse_args()
    man,q=custody()
    state={'exact_receipts_and_inputs':len(man['exact_leaves']),'public_aggregate_rows_matched':144,
           'historic_grade_rows_matched':len(q),'selector_sha256':S}
    if not a.custody_only:
        state.update(regrade(man,q))
    print(json.dumps(state,sort_keys=True))

if __name__=='__main__':
    main()
