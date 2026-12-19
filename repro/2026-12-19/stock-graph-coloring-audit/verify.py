#!/usr/bin/env python3
"""Check the already-recorded GC10 returns; never generate assignments."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
E = HERE / 'evidence/gc10'
GRAPHS = 192
ADJ_SHA = '97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c'

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def verify_custody():
    m = read(HERE / 'MANIFEST.json')['exact_files']
    check(len(m)==16, 'replay roster changed')
    for n,r in m.items():
        p=PurePosixPath(n)
        check(not p.is_absolute() and '..' not in p.parts, 'unsafe release name')
        f=HERE/n
        check(not f.is_symlink() and f.resolve().is_relative_to(HERE) and
              f.stat().st_size==r['bytes'] and sha(f.read_bytes())==r['sha256'], f'invalid {n}')
    eb = read(E/'ebr-complete.json')
    er = read(E/'ebr-cold-grade.json')
    cc = read(E/'cram-complete.json')
    ex = read(E/'exposure-receipt.json')
    check(eb['archive']==er['raw']==m['evidence/gc10/ebr-terminal.npz']['sha256']
          and er['exposure_file_sha']==ex['original_exact_structure_receipt_sha256']
          and set(cc['result'])=={'0','1','2'}, 'role/stored-raw receipt changed')
    check(ex['test_adjacencies_sha256']==ADJ_SHA and ex['graph_count']==192 and
          ex['overlap_rows']==181 and len(ex['novel_test_rows'])==11 and sum(ex['solution_counts'])==1783,
          'frozen population definition changed')
    for s,x in cc['result'].items():
        check(x['raw']==m[f'evidence/gc10/cram-seed-{s}.npz']['sha256'], f'raw CRAM seed {s} changed')
    e=er['sets']['gtan<0.2']['all']
    rows=[dict(model='EBR',fixed_weight_runs='1',sampling_seed='0',graphs=str(e['n']),
        first_legal=str(e['first_valid']),native_selected_legal=str(e['lowest_raw_energy_valid']),
        min_energy_legal=str(e['lowest_raw_energy_valid']),pool_coverage=str(e['any_valid']))]
    for s,x in sorted(cc['result'].items()):
        z=x['counts']['all']
        rows.append(dict(model='CRAM',fixed_weight_runs='1',sampling_seed=s,graphs=str(z['graphs']),
        first_legal=str(z['first_valid']),native_selected_legal=str(z['source_majority_valid']),
        min_energy_legal=str(z['lowest_energy_valid']),pool_coverage=str(z['any_valid'])))
    with (HERE/'gc10-counts.csv').open(newline='') as f:
        check(list(csv.DictReader(f))==rows, 'summary differs from signed incoming grades')
    return er,cc,ex

def native_majority(words,energy):
    pool={}
    for i,(word,score) in enumerate(zip(words,energy,strict=True)):
        label=tuple(word)
        n,total,first=pool.get(label,(0,0.,i))
        pool[label]=(n+1,total+float(score),first)
    return max(pool.values(),key=lambda x:(x[0],-x[1]/x[0]))[2]

def canonical(word):
    labels={}
    return tuple(labels.setdefault(int(v),len(labels)) for v in word)

def regrade(adj_path, er, cc, ex):
    import numpy as np
    # One exact, previously-published input byte identity is permitted, not an
    # arbitrary/adaptive graph cohort. The provider file is not redistributed.
    check(sha(adj_path.read_bytes())==ADJ_SHA, 'not the original fixed GC10 adjacency file')
    a=np.load(adj_path,allow_pickle=False)
    check(a.shape==(192,10,10) and np.isin(a,(0,1)).all() and np.array_equal(a,a.swapaxes(1,2))
          and not np.diagonal(a,axis1=1,axis2=2).any(), 'unexpected adjacency layout')
    i,j=np.triu_indices(10,k=1)
    gidx=np.arange(192)
    adjacency=a[:,i,j].astype(bool)
    seen=np.ones(192,dtype=bool);seen[ex['novel_test_rows']]=False
    sol=np.array(ex['solution_counts'])
    for s,r in sorted(cc['result'].items()):
        with np.load(E/f'cram-seed-{s}.npz',allow_pickle=False) as t:
            b,e=t['boards'],t['direct_energy']
            check(b.shape==(192,20,10) and np.isin(b,(0,1,2)).all() and e.shape==(192,20)
                  and np.isfinite(e).all(), 'stored CRAM words or scores changed')
            bad=((b[:,:,i]==b[:,:,j])&adjacency[:,None,:]).sum(-1)
            check(np.array_equal(bad,t['conflicts']), 'candidate edge conflicts disagree')
        valid=bad==0
        pick=e.argmin(1)
        native=np.array([native_majority(x,y) for x,y in zip(b,e,strict=True)])
        keep=np.array([len({canonical(v) for v,ok in zip(row,good,strict=True) if ok})
                       for row,good in zip(b,valid,strict=True)])
        for k,m in [('all',np.ones(192,dtype=bool)),('train-isomorph',seen),('no-train-isomorph',~seen)]:
            p=r['counts'][k]
            check([p[z] for z in ('first_valid','source_majority_valid','lowest_energy_valid','any_valid',
                                  'distinct_after_full_color_quotient','published_coverage_denominator',
                                  'common_capped_denominator')]==
                  [int(valid[m,0].sum()),int(valid[gidx[m],native[m]].sum()),int(valid[gidx[m],pick[m]].sum()),
                   int(valid[m].any(1).sum()),int(keep[m].sum()),int(sol[m].sum()),int(np.minimum(sol[m],20).sum())],
                  f'CRAM exact counts differ in {s}:{k}')
    with np.load(E/'ebr-terminal.npz',allow_pickle=False) as t:
        y,e,g=t['decode'],t['energy_raw'],t['gtan']
        check(y.shape==(4,20,192,10) and e.shape==g.shape==(4,20,192)
              and np.isfinite(e).all() and np.isfinite(g).all() and np.array_equal(t['ids'],gidx),
              'stored EBR return shape/identity changed')
    s,u=np.meshgrid(np.arange(20),gidx,indexing='ij')
    for policy,depth in [('fixed-D4',np.full((20,192),3)),
                        ('gtan<0.2',np.where((g<.2).any(0),(g<.2).argmax(0),3))]:
        word=y[depth,s,u]; energy=e[depth,s,u]
        valid=(np.isin(word,(3,4,5)).all(-1) & ~((word[:,:,i]==word[:,:,j])&adjacency[None,:,:]).any(-1))
        win=energy.argmin(0)
        keep=np.array([len({canonical(v) for v,ok in zip(row,good,strict=True) if ok})
                       for row,good in zip(word.transpose(1,0,2),valid.T,strict=True)])
        for k,m in [('all',np.ones(192,dtype=bool)),('seen-isomorph',seen),('no-train-isomorph',~seen)]:
            p=er['sets'][policy][k]
            check([p[z] for z in ('first_valid','lowest_raw_energy_valid','any_valid',
                                  'canonical_returned_partitions','coverage_uncapped_denominator','coverage_denominator')]==
                  [int(valid[0,m].sum()),int(valid[win[m],gidx[m]].sum()),int(valid[:,m].any(0).sum()),
                   int(keep[m].sum()),int(sol[m].sum()),int(np.minimum(sol[m],20).sum())],
                  f'EBR exact counts differ in {policy}:{k}')
    return {'checked_graphs':GRAPHS,'source_replays':4,'raw_GC10_scoring':'matched native signed validity and coverage counts'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adjacency',type=Path,help='optional original released GC10 test_adjacencies.npy')
    a=p.parse_args()
    er,cc,ex=verify_custody()
    state={'custody':'passed','reported_summary_rows':4,'archived_8_vertex_analysis':'metadata only'}
    if a.adjacency:
        state.update(regrade(a.adjacency,er,cc,ex))
    print(json.dumps(state,sort_keys=True))

if __name__=='__main__':
    main()
