#!/usr/bin/env python3
"""Verify the stored, finite single-path benchmark. No model or GPU required."""
import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.util
import io
from itertools import product
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
POLICY = '8915f6e1fa0efa553fb13f17c137cfffb095929fa90fc23783609812841b9a55'
MODELS, TRAIN, SEEDS = ('strm', 'attention', 'pairs'), (6, 12, 24), (11, 29, 53)
HS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 64, 66, 72)
EXPOSURE = (6, 12, 18, 24, 36, 48, 72)
COMPACT = (12, 24, 36, 48, 60, 72)


def check(test, why):
    if not test:
        raise ValueError(why)


def sha(body):
    return hashlib.sha256(body).hexdigest()


def stamp(z, leaf, receipts, digest=None):
    check(leaf in receipts, f'not a released path: {leaf}')
    body = z.read(leaf)
    r = receipts[leaf]
    check(sha(body) == r['sha256'] and len(body) == r['bytes'] and
          (digest is None or digest == r['sha256']), f'archive digest: {leaf}')
    return json.loads(body)


def unpack(z, leaf, receipts, digest, np):
    check(leaf in receipts and receipts[leaf]['sha256'] == digest, f'unbound NPZ: {leaf}')
    with np.load(io.BytesIO(z.read(leaf)), allow_pickle=False) as reader:
        return {key: reader[key] for key in reader.files}


def roster(z, receipts):
    gate = stamp(z, 'selection.json', receipts, POLICY)
    reg = stamp(z, 'data/registration.json', receipts, gate['preheld_data_seal'])
    held = stamp(z, 'data/held-receipt.json', receipts)
    terminal = stamp(z, 'native-eval/complete.json', receipts)
    raw = stamp(z, 'native-eval/main-native-complete.json', receipts, terminal['main_native'])
    tags = {f'{m}-T{t}-s{s}' for m, t, s in product(MODELS, TRAIN, SEEDS)}
    check(held['selector_sha'] == raw['selector'] == POLICY and
          held['preheld_data_seal'] == gate['preheld_data_seal'] and
          gate['not_materialized_before_policy'] is True and
          set(held['manifest']) == {str(h) for h in HS}, 'selection or panel mismatch')
    check(set(gate['terminal_receipts']) == set(raw['stamps']) == set(terminal['companions']) == tags,
          'fit roster incomplete')
    for role, files in reg['development'].items():
        for h, row in files.items():
            check(receipts[f'data/{role}-H{h}.npz']['sha256'] == row['sha'], 'bad train/DEV receipt')
    for name in tags:
        ch = gate['terminal_receipts'][name]
        fit = stamp(z, ch['receipt'], receipts, ch['sha'])
        check(fit['manifest']['step_count'] == 384, 'fit optimizer budget changed')
        done = stamp(z, f'held/done-{name}.json', receipts, raw['stamps'][name])
        check(done['selection_sha'] == POLICY and set(done['actors']) == {f'{name}-H{h}.json' for h in HS},
              f'incomplete panel: {name}')
        for h in HS:
            f = f'{name}-H{h}'
            r = stamp(z, f'held/{f}.json', receipts, done['actors'][f+'.json'])
            check(r['selection_sha'] == POLICY and r['weights_sha'] == ch['weights_sha'] and
                  r['raw_sha'] == receipts[f'held/{f}.npz']['sha256'],
                  f'broken selector / frozen-fit / emitted-word link: {f}')
    return gate, reg, held, terminal


def compute(z, receipts, gate, held, terminal):
    import numpy as np
    # This original independent operator is small, NumPy-only and already source-pinned.
    spec = importlib.util.spec_from_file_location('l19_independent', ROOT/'experiments/L19/cold_l19.py')
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(module)
    got = {}
    seeds_tapes = {}
    primary = companion = width_cells = 0

    def current(key, raw, caps, q):
        d = {k: v[:q] for k, v in board.items()}
        return module.measure(d, sites[:q], truth[:q], raw, caps, key)

    def verify_summary(v, metadata, q):
        check(metadata['pairs'] == q and metadata['both_full'] == v['whole'].sum(0).tolist() and
              metadata['both_far'] == v['far'].sum(0).tolist() and
              metadata['number_correct_by_distance'] == v['path'].sum(0).tolist() and
              metadata['median_correct_prefix'] == np.median(v['prefix'],axis=0).tolist(),
              'companion metadata falls outside exact preserved words')

    for h in HS:
        caps = module.caps_for(h)
        q = held['manifest'][str(h)]
        check((q['pairs'],q['ambient'],q['active']) == (48,145,2*h+1), 'unqualified panel')
        board = unpack(z, f'data/held-H{h}.npz', receipts, q['sha'], np)
        sites, truth = module.qualify(board, h, 145, 48, module.l19_named_identity, f'H{h}')
        grouped = defaultdict(list)
        for m,t,s in product(MODELS, TRAIN, SEEDS):
            name = f'{m}-T{t}-s{s}'
            tag = f'{name}-H{h}'
            raw = stamp(z, f'held/{tag}.json', receipts)
            module.clock_check(raw,m,t,s,h,seeds_tapes)
            word = unpack(z, f'held/{tag}.npz',receipts,raw['raw_sha'],np)
            val = current(tag,word,caps,48)
            primary += word['bits'].shape[0]*word['bits'].shape[1]*word['bits'].shape[2]
            grouped[m,t].append(val)
            got[m,t,h,str(s)] = val
            branch = f'companion/{name}'
            if h in EXPOSURE or (h in COMPACT and s==29):
                close = stamp(z, branch+'/complete.json',receipts,terminal['companions'][name])
                check(close['selection_sha']==POLICY,'stale companion selector')
            if h in EXPOSURE:
                leaf=f'positions-H{h}.json'
                rec=stamp(z,f'{branch}/{leaf}',receipts,close['report'][leaf])
                ck=tuple(sorted({64,128,2*h}))
                check(rec['selector']==POLICY and rec['free_positions']==18432 and
                      rec['epoch']=={6:384,12:192,24:96}[t] and tuple(rec['caps'])==ck, 'bad label-position intervention')
                case=unpack(z,rec['raw']['relative'],receipts,rec['raw']['sha'],np)
                if rec['reused']:
                    inds=[caps.index(k) for k in ck]
                    case=dict(bits=case['bits'][:24,:,inds,:],ids=case['ids'][:24],caps=np.array(ck))
                verify_summary(current(leaf,case,ck,24),rec['metrics'],24)
                companion+=1
            if h in COMPACT and s==29:
                leaf=f'compact-H{h}'
                rec=stamp(z,f'{branch}/{leaf}.json',receipts,close['report'][leaf+'.json'])
                case=unpack(z,f'{branch}/{leaf}.npz',receipts,rec['raw_sha'],np)
                check(rec['selector']==POLICY and rec['same_active_Gaussian_width_removal'] and
                      rec['wide_clock']['start_sha']==rec['compact_clock']['start_sha'] and
                      np.array_equal(case['wide'], word['bits'][:16,:,caps.index(128):caps.index(128)+1,:]),
                      'width control changed original return or its start')
                check(h!=72 or np.array_equal(case['wide'],case['compact']),'equal-width control changed')
                for k in ('wide','compact'):
                    val=current(leaf,dict(bits=case[k],ids=case['ids'],caps=case['caps']),(128,),16)
                    verify_summary(val,rec[k+'_metrics'],16)
                width_cells+=1
        for (m,t), ll in grouped.items():
            got[m,t,h,'pooled-fixed-seeds'] = {k:np.concatenate([v[k] for v in ll])
                                              for k in ('whole','far','prefix')}
    check((primary,companion,width_cells)==(326592,189,54),'incomplete scientific grid')
    expected=set()
    all_csv=HERE/'metrics/cold-held-main-counts.csv'
    with all_csv.open(newline='') as inp:
        for x in csv.DictReader(inp):
            m,t,h,s,k=x['model'],int(x['train_h']),int(x['test_h']),x['seed'],int(x['K'])
            j=module.caps_for(h).index(k)
            val=got[m,t,h,s]
            checks=(int(x['pairs']),int(x['full']),int(x['far']))
            check(checks==(len(val['whole']),int(val['whole'][:,j].sum()),int(val['far'][:,j].sum())),
                  f'CSV exact count differs: {m,t,h,s,k}')
            key=(m,t,h,s,k)
            check(key not in expected,'duplicate CSV row')
            expected.add(key)
    check(expected=={(m,t,h,s,k) for m,t,h,s in got for k in module.caps_for(h)},'CSV row domain incomplete')
    return {'graded_binary_witnesses':primary, 'csv_rows_verified':len(expected), 'matched_position_cells':companion,
            'width_control_cells':width_cells, 'fit_seed_groups':27}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--custody-only', action='store_true',help='verify immutable files and bindings, without NumPy grading')
    args=parser.parse_args()
    man=json.loads((HERE/'MANIFEST.json').read_bytes())
    arch=man['archive']
    file=HERE/'words-and-fixtures.zip'
    check(man['selector_sha256']==POLICY and arch['file']==file.name and
          file.stat().st_size==arch['bytes'] and sha(file.read_bytes())==arch['sha256'],'archive envelope changed')
    check(sha((HERE/'metrics/cold-held-main-counts.csv').read_bytes())==man['primary_csv_sha256'],'primary table changed')
    receipts={x['path']:x for x in arch['members']}
    with zipfile.ZipFile(file) as z:
        check(len(z.infolist()) == len(arch['members']) == len(receipts) == 1256 and
              set(z.namelist()) == set(receipts), 'release members changed')
        for q in z.infolist():
            p=PurePosixPath(q.filename)
            check(not p.is_absolute() and '..' not in p.parts and not q.is_dir() and
                  receipts[q.filename]['bytes']==q.file_size and
                  sha(z.read(q))==receipts[q.filename]['sha256'],f'bad member: {q.filename}')
        gate,_,held,terminal=roster(z,receipts)
        result=dict(archived_members=len(receipts),archive_sha256=arch['sha256'],selector_sha256=POLICY,
                    analysis='custody only' if args.custody_only else 'independent fixed-trajectory regrade')
        if not args.custody_only:
            result.update(compute(z,receipts,gate,held,terminal))
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':
    main()
