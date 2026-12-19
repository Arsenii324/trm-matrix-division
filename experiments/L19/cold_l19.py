"""Independent, pure-NumPy grade for fixed-width L19 pinned chain trajectories.

No models, training tapes, or development selection logic. The smoke test is
fully synthetic. Production inputs must be explicitly released and sealed.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E18_SOURCE = HERE.parent / 'E18/cold_held.py'
E18_SHA = '8f50af24c8a8f460711e280943413c5a0dc0c3392d4e83adf8ad872a33120366'
if hashlib.sha256(E18_SOURCE.read_bytes()).hexdigest() != E18_SHA:
    raise ValueError('independent verified E18 primitive source changed')
spec = importlib.util.spec_from_file_location('e18_qualified_cold_primitives', E18_SOURCE)
prev = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True
spec.loader.exec_module(prev)
req, parity_ok, walk_path, cell = prev.req, prev.parity_ok, prev.walk_path, prev.cell

MODELS = ('strm', 'attention', 'pairs')
TRAIN_LENGTHS = (6, 12, 24)
TEST_LENGTHS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 64, 66, 72)
SEEDS = (11, 29, 53)
WIDTH, PAIRED_N = 145, 48
COMMON_CAPS = (8, 16, 24, 32, 48, 64, 96, 128, 160)
INPUT_KEYS = ('A', 'b', 'known', 'order', 'truth', 'root', 'ids', 'skeleton')
RAW_KEYS = ('bits', 'ids', 'caps')


def caps_for(h):
    return tuple(sorted(set(COMMON_CAPS + (2 * h,))))


def row_name(m, t, s, h):
    return f'{m}-T{t}-s{s}-H{h}'


def e18_named_identity(data, i, h):
    a, b, pins = (data[key][i] for key in ('A', 'b', 'known'))
    req(prev.named_digest(a, np.zeros(h, dtype=np.int8), (pins < 0).astype(np.int8)) == data['skeleton'][i]
        and all(prev.named_digest(a, b[v], pins) == data['ids'][i, v] for v in range(2)), 'named IDs disagree with raw board')


def active_name(a, p):
    # L19 key-wire: absolute names of active sites and their free/known flags;
    # omit all degree-zero sites, don't incorporate width or known-bit values.
    if p.ndim == 2:
        req(np.array_equal(p < 0, np.broadcast_to(p[0] < 0, p.shape)), 'prior views disagree on known/free status')
        p = p[0]
    coords = np.nonzero(a)
    req(a.ndim == 2 and p.shape == (a.shape[1],) and (a.sum(-1) == 3).all(), 'invalid sparse path key input')
    pos = coords[1].reshape(len(a), 3)
    triples = [tuple((int(j), int(p[j] < 0)) for j in row) for row in pos]
    return hashlib.sha256(repr(sorted(triples)).encode()).hexdigest()


def l19_named_identity(data, i, h):
    e18_named_identity(data, i, h)
    req(active_name(data['A'][i], data['known'][i]) == data['named'][i], 'ghost-insensitive key disagrees')


def exposure_recheck(root, h, registered, release, held_names):
    private = root / 'artifacts/L19'
    group = release['manifest'][str(h)]
    table, previous = {}, set()
    for path, digest in group['earlier_allowlist'].items():
        src = prev.owned_path(root, path)
        req(src.is_relative_to(root / 'artifacts') and src.parts[len(root.parts)+1] in ('E11','E18'),
            'earlier exclusion outside read-only E11/E18 scope')
        old = prev.load_npz(src, digest, ('A','known'))
        keys = {active_name(a[:h], p) for a,p in zip(old['A'],old['known'],strict=True)}
        previous.update(keys)
        table[path] = dict(sha=digest, prior_distinct_active_name_keys=len(keys))
    scopes = dict(prior=previous)
    for role in ('train','dev'):
        records = registered['development'][role]
        if str(h) not in records:
            continue
        v = records[str(h)]
        path = f'data/{role}-H{h}.npz'
        got = prev.load_npz(private / path, v['sha'], ('A','known','named'))
        keys = [active_name(a,p) for a,p in zip(got['A'],got['known'],strict=True)]
        req(len(keys) == len(set(keys)) == v['pairs'] and np.array_equal(keys,got['named']), f'{role}: active keys differ')
        scopes[role] = set(keys)
        table[path] = dict(sha=v['sha'], preheld_distinct_active_name_keys=len(keys))
    req(group['excluded'] == len(set().union(*scopes.values())), 'inactive-width-independent exclusion count differs')
    scopes['held'] = set(held_names)
    overlap = {f'{a} and {b}':len(scopes[a] & scopes[b]) for a,b in combinations(scopes,2)}
    req(not any(overlap.values()), 'earlier or other split already contains a held named geometry')
    return dict(checked_sources=table, active_named_overlap=overlap,
                not_isomorphism_disjoint='Within each H, all isolated paths are isomorphic.')


def input_seals(root, selector_sha):
    private = root / 'artifacts/L19'
    terms, _ = prev.receipt(private / 'selection.json', selector_sha)
    data = private / 'data'
    reg, rd = prev.receipt(data / 'registration.json', terms['preheld_data_seal'])
    release, hd = prev.receipt(data / 'held-receipt.json')
    req(terms['not_materialized_before_policy'] is True and reg['first_held_depends_on_selector'] is True and
        release['selector_sha'] == selector_sha and release['preheld_data_seal'] == rd,
        'not a held release tied to predeclared policy and roles')
    req(reg['N'] == WIDTH and tuple(reg['plans']['held'][0]) == TEST_LENGTHS and
        reg['plans']['held'][1] == PAIRED_N and tuple(reg['plans']['train'][0]) == TRAIN_LENGTHS and
        set(release['manifest']) == {str(h) for h in TEST_LENGTHS}, 'released dimensions changed')
    req(tuple(terms['main_caps']) == COMMON_CAPS and terms['test_exact_twoH'] is True, 'selector did not freeze the grade cap axis')
    producer = root/'experiments/L19'
    for path, digest in (('l19_data.py',reg['generator_sha']),('plan.md',reg['plan_sha']),
        ('l19_eval.py',terms['source_sha']),('l19_infer.py',terms['infer_sha'])):
        req(prev.seal(producer/path) == digest, f'{path}: sealed producer/protocol source differs')
    for path,digest in terms['timing_shas'].items():
        req(prev.seal(prev.owned_path(private,path)) == digest, 'preheld timebook hash differs')
    for row in terms['terminal_receipts'].values():
        req(prev.seal(prev.owned_path(private,row['receipt'])) == row['sha'], 'terminal source fit receipt hash changed')
    for h in TEST_LENGTHS:
        v=release['manifest'][str(h)]
        req(v['ambient'] == WIDTH and v['active'] == 2*h+1 and v['pairs'] == PAIRED_N and
            prev.HEX.fullmatch(v['sha']), 'input lock metadata changed')
    return private, terms, reg, release, rd, hd


def qualify(data, h, width, n_pairs, identity, label):
    """Rebuild each unique known path; ignore stored root/order/answer when deriving it."""
    a, b, pins, order, truth, root, ids, skeleton = (data[k] for k in INPUT_KEYS)
    q, n = n_pairs, width
    req(n >= 2*h + 1 and (a.shape, b.shape, pins.shape, order.shape, truth.shape, root.shape, ids.shape, skeleton.shape) ==
        ((q,h,n), (q,2,h), (q,n), (q,h), (q,2,n), (q,), (q,2), (q,)), f'{label}: exact width and shapes')
    req(all(x.dtype == np.int8 for x in (a,b,pins,truth)) and
        all(np.issubdtype(x.dtype, np.integer) for x in (order,root)), f'{label}: bad dtype')
    req(all(np.isin(x,(0,1)).all() for x in (a,b,truth)) and np.isin(pins,(-1,0,1)).all(), f'{label}: bad domain')
    degree = a.sum(1)
    req((a.sum(-1) == 3).all() and ((pins < 0).sum(-1) == h).all(), f'{label}: arity or free size')
    req((degree[pins < 0] > 0).all() and (degree[pins >= 0] <= 1).all() and
        (((degree != 0) & (pins >= 0)).sum(-1) == h + 1).all() and
        ((degree == 0).sum(-1) == n - 2*h - 1).all(), f'{label}: reused pin or active/inert routing mismatch')
    req(ids.dtype.kind == skeleton.dtype.kind == 'U' and
        all(prev.HEX.fullmatch(t) for t in (*ids.ravel(), *skeleton)), f'{label}: malformed named IDs')
    req(len(set(ids.ravel())) == 2*q and len(set(skeleton)) == q, f'{label}: duplicate named IDs')
    if identity is l19_named_identity:
        named = data['named']
        req(named.shape == (q,) and named.dtype.kind == 'U' and len(set(named)) == q and
            all(prev.HEX.fullmatch(t) for t in named), f'{label}: bad active-geometry keys')
    sites = np.nonzero(a)[-1].reshape(q,h,3)
    answer = np.empty_like(truth)
    for i, site in enumerate(sites):
        try:
            r, o, y = walk_path(site,pins[i],b[i])
            req(root[i] == r and np.array_equal(order[i],o), 'root/order disagree with actual rows')
            req(np.array_equal(np.flatnonzero(b[i,0] != b[i,1]), [r]), 'not solely a first-RHS edit')
            req(np.array_equal(y[0] != y[1], pins[i] < 0), 'changed RHS fails to flip exactly the free path')
            req(np.array_equal(y, truth[i]), 'stored truth differs from independently forced solution')
            identity(data,i,h)
        except ValueError as exc:
            raise ValueError(f'{label} row {i}: {exc}') from exc
        answer[i] = y
    req(parity_ok(answer[:,:,None],sites,b).all(), f'{label}: independent parity check failed')
    return sites,answer


def measure(data, sites, answer, raw, caps, label):
    res = cell(data,sites,answer,raw,caps,label)
    prefix = np.logical_and.accumulate(res['path'], axis=-1).sum(-1)
    req(np.array_equal(prefix == data['A'].shape[1], res['whole']), f'{label}: complete prefix proof failed')
    return dict(res,prefix=prefix)


def span(a, caps):
    base = [caps.index(c) for c in COMMON_CAPS]
    reached = a.any(1)
    first = np.where(reached, a.argmax(1), len(caps))
    old, late = a[:,caps.index(64)], a[:,caps.index(160)]
    return dict(any_common_count=int(a[:,base].any(1).sum()), any_recorded_count=int(reached.sum()),
                first_recorded_counts=np.bincount(first,minlength=len(caps)+1).tolist(),
                final64_to160_gained=int((~old & late).sum()), final64_to160_lost=int((old & ~late).sum()))


def summarize(v, h, caps):
    prefix = v['prefix']
    return dict(paired_n=len(prefix), both_full=v['whole'].sum(0).tolist(), both_far=v['far'].sum(0).tolist(),
        prefix_median=np.median(prefix,axis=0).tolist(), prefix_mean=prefix.mean(0).tolist(),
        prefix_median_fraction=(np.median(prefix,axis=0)/h).tolist(),
        prefix_distribution=[np.bincount(prefix[:,j],minlength=h+1).tolist() for j in range(len(caps))],
        both_correct_by_distance=v['path'].sum(0).tolist(), any_flip_by_distance=v['flip_path'].sum(0).tolist(),
        full_by_view=v['full_by_view'].sum(0).tolist(), far_by_view=v['far_by_view'].sum(0).tolist(),
        full_coverage=span(v['whole'],caps), far_coverage=span(v['far'],caps))


def contrasts(cells, h, caps, bootstrap):
    """Pair identical held geometries and matched fit-seed labels within one H only."""
    patterns = [((m,t2),(m,t1)) for m,(t1,t2) in product(MODELS,combinations(TRAIN_LENGTHS,2))]
    patterns += [((m1,t),(m2,t)) for t,(m1,m2) in product(TRAIN_LENGTHS,combinations(MODELS,2))]
    q = len(next(iter(cells.values()))['whole'])
    rng = np.random.default_rng(np.random.SeedSequence([61417029,h]))
    ix = rng.integers(0,q,size=(bootstrap,q),dtype=np.int16)
    out = {}
    for a,b in patterns:
        pair = {}
        for key in ('whole','far','prefix'):
            z = np.stack([cells[*a,s][key].astype(np.int16)-cells[*b,s][key] for s in SEEDS])
            scale = 100/h if key == 'prefix' else 100
            case = z.mean(0)
            r = dict(delta_pp=(scale*case.mean(0)).tolist(), count_or_prefix_delta=z.sum((0,1)).tolist(),
                per_seed_count_or_prefix_delta=z.sum(1).tolist())
            if bootstrap:
                dist = np.concatenate([case[ind].mean(1) for ind in np.array_split(ix,1+bootstrap//128)])
                r['fixed_fit_paired_geometry_pointwise_95_pc_pp'] = (scale*np.quantile(dist,[.025,.975],axis=0)).T.tolist()
            pair[key] = r
        out[f'{a[0]}-T{a[1]} minus {b[0]}-T{b[1]}'] = pair
    return out


def aggregate(cells, h, caps, bootstrap):
    req(set(cells) == set(product(MODELS,TRAIN_LENGTHS,SEEDS)), 'missing member of matched seed/method/train-length roster')
    board = {f'{m}-T{t}-s{s}':summarize(cells[m,t,s],h,caps) for m,t,s in cells}
    for m,t in product(MODELS,TRAIN_LENGTHS):
        pooled = {k:np.concatenate([cells[m,t,s][k] for s in SEEDS]) for k in cells[m,t,SEEDS[0]]}
        board[f'{m}-T{t}-spooled-fixed-seeds'] = summarize(pooled,h,caps)
    return dict(caps=caps, actors=board, paired_contrasts=contrasts(cells,h,caps,bootstrap),
                independent_geometries=len(next(iter(cells.values()))['whole']))


def render_csv(report):
    io0 = io.StringIO(newline='')
    w = csv.writer(io0,lineterminator='\n')
    w.writerow(('panel','model','train_h','test_h','seed','K','pairs','full','far',
        'H_test_over_H_train','K_over_H_test','common_K','exact_2H','independent_geometry_n','both_full_pct',
        'both_far_pct','paired_prefix_median','paired_prefix_median_fraction','paired_prefix_mean',
        'any_common_full_n','any_common_far_n','any_recorded_full_n','any_recorded_far_n'))
    for h in sorted(map(int,report)):
        cell = report[str(h)]
        for m,t,s in product(MODELS,TRAIN_LENGTHS,(*SEEDS,'pooled-fixed-seeds')):
            g = cell['actors'][f'{m}-T{t}-s{s}']; q = g['paired_n']
            for j,k in enumerate(cell['caps']):
                a,b = g['both_full'][j],g['both_far'][j]
                w.writerow(('main' if isinstance(s,int) else 'pooled-summary',m,t,h,s,k,q,a,b,
                    f'{h/t:.8g}',f'{k/h:.8g}',int(k in COMMON_CAPS),int(k == 2*h),cell['independent_geometries'],
                    f'{100*a/q:.6f}',f'{100*b/q:.6f}',g['prefix_median'][j],
                    f'{g["prefix_median_fraction"][j]:.8f}',f'{g["prefix_mean"][j]:.8f}',
                    g['full_coverage']['any_common_count'],g['far_coverage']['any_common_count'],
                    g['full_coverage']['any_recorded_count'],g['far_coverage']['any_recorded_count']))
    return io0.getvalue()


def clock_check(rec,m,t,s,h,tapes):
    c=rec['clock']; cap=caps_for(h)
    req((rec['method'],rec['Htrain'],rec['seed'],rec['H']) == (m,t,s,h), 'wrong actor identity')
    # K may denote the selected readout list or the physical trajectory cap;
    # the raw caps themselves are checked independently and must match exactly.
    req((tuple(rec['K']) == cap if isinstance(rec['K'],list) else rec['K'] == cap[-1]), 'wrong receipt cap')
    req(isinstance(c['batch'],int) and 0 < c['batch'] <= PAIRED_N and c['microsteps'] == cap[-1]
        and c['physical_module_calls'] == 2 * math.ceil(PAIRED_N/c['batch']) * cap[-1], 'not one full paired rollout')
    req(c['n_chains'] == 1 and c['compact'] is False and c['physical_site_width'] == WIDTH and
        c['timing_kind'] == 'one continued max-cap trace, instrumentation included', 'not the main uninterrupted width-preserved trace')
    a={'strm':0.,'attention':64.,'pairs':48.}[m]
    req(c['actual_alpha'] == a, 'unexpected EBR step scale')
    n=math.ceil(PAIRED_N/c['batch']); tape=c['start_sha']
    req(c['active_start_sha'] == tape, 'primary trace changed active starts relative to full native tensor')
    if m == 'strm':
        req(tape in ({},[]), 'unexpected stochastic start for STRM')
    else:
        req(isinstance(tape,dict) and set(tape) == {str(j) for j in range(n)} and
            all(prev.HEX.fullmatch(v) for v in tape.values()), 'Gaussian start tape incomplete')
        req((c['batch'],tape) == tapes.setdefault((h,s),(c['batch'],tape)), 'cross-training/EBR-family Gaussian mismatch')
    ties=c['recorded_output_ties']
    req(isinstance(ties,int) and 0 <= ties <= PAIRED_N*2*len(cap)*h, 'invalid tie counter')
    req(all(math.isfinite(c[k]) and c[k] > 0 for k in ('cpu_s','wall_s')) and
        math.isclose(c['mean_cpu_ms'],c['cpu_s']*1000/(PAIRED_N*2),rel_tol=1e-12), 'invalid recorded cost')


def raw_roster(private,term,selector_sha):
    held=private/'held'
    stamps, dossier, tapes = {}, {}, {}
    names={f'{m}-T{t}-s{s}' for m,t,s in product(MODELS,TRAIN_LENGTHS,SEEDS)}
    req(set(term['terminal_receipts']) == names, 'terminal fit identities do not cover the planned grid')
    final, final_sha=prev.receipt(private/'native-eval/main-native-complete.json')
    req(final['selector'] == selector_sha and set(final['stamps']) == names, 'final native gate incomplete/wrong selector')
    for m,t,s in product(MODELS,TRAIN_LENGTHS,SEEDS):
        who=f'{m}-T{t}-s{s}'; chosen=term['terminal_receipts'][who]
        req(prev.seal(prev.owned_path(private,chosen['weights'])) == chosen['weights_sha'], f'{who}: terminal weight bytes differ')
        done, stamps[who] = prev.receipt(held/f'done-{who}.json',final['stamps'][who])
        req(done['selection_sha'] == selector_sha, f'{who}: raw roster belongs to another selector')
        parts=done.get('actors',done.get('receipts'))
        req(isinstance(parts,dict) and set(parts) == {row_name(m,t,s,h)+'.json' for h in TEST_LENGTHS},
            f'{who}: actor did not finish exact all-length raw receipts')
        for h in TEST_LENGTHS:
            name=row_name(m,t,s,h)
            path=held/f'{name}.npz'; side=path.with_suffix('.json')
            rec, digest = prev.receipt(side,parts[side.name])
            req(rec['selection_sha'] == selector_sha and rec['weights_sha'] == chosen['weights_sha'] and
                prev.HEX.fullmatch(rec['raw_sha']) and path.is_file() and rec['one_start_no_analytic_check'] is True,
                f'{name}: raw/selection/weights/one-start discipline unbound')
            clock_check(rec,m,t,s,h,tapes)
            dossier[m,t,s,h] = (path,rec,digest)
    return dossier,stamps,final_sha


def grade(root,selector_sha,bootstrap):
    root=root.resolve()
    private, terms, registered, release, reg_sha, hold_sha = input_seals(root,selector_sha)
    actors,stamps,final_sha=raw_roster(private,terms,selector_sha)
    gradebook,total={},0
    for h in TEST_LENGTHS:
        inputs=release['manifest'][str(h)]
        data=prev.load_npz(private/f'data/held-H{h}.npz',inputs['sha'],(*INPUT_KEYS,'named'))
        sites,y=qualify(data,h,WIDTH,PAIRED_N,l19_named_identity,f'H{h} held')
        exposure=exposure_recheck(root,h,registered,release,data['named'])
        caps=caps_for(h); cells={}; sources={}
        for m,t,s in product(MODELS,TRAIN_LENGTHS,SEEDS):
            name=row_name(m,t,s,h); path,rec,digest=actors[m,t,s,h]
            raw=prev.load_npz(path,rec['raw_sha'],RAW_KEYS)
            cells[m,t,s]=measure(data,sites,y,raw,caps,name)
            total+=PAIRED_N*2*len(caps)
            sources[f'{m}-T{t}-s{s}']=dict(sha=rec['raw_sha'],row_receipt_sha=digest,weights_sha=rec['weights_sha'],clock=rec['clock'])
        gradebook[str(h)]=aggregate(cells,h,caps,bootstrap)|{'input_sha':inputs['sha'],'raw_sources':sources,'exact_split_recheck':exposure}
    req(len(actors) == len(MODELS)*len(TRAIN_LENGTHS)*len(SEEDS)*len(TEST_LENGTHS) and
        total == len(MODELS)*len(TRAIN_LENGTHS)*len(SEEDS)*PAIRED_N*2*sum(len(caps_for(h)) for h in TEST_LENGTHS),
        'partial actor/witness accounting')
    return dict(name='L19 independent cold primary',selector_sha=selector_sha,registration_sha=reg_sha,held_receipt_sha=hold_sha,
        grader_sha=prev.seal(Path(__file__)),qualified_e18_source_sha=E18_SHA,done_stamps_sha=stamps,main_native_complete_sha=final_sha,
        num_actors=len(stamps),num_raw_traces=len(actors),graded_binary_witnesses=total,paired_geometry_n=PAIRED_N,
        bootstrap_reps=bootstrap,bootstrap_scope='pointwise intervals, geometry-block inside H, conditional on three fixed fits',
        scope='No scoring before sealed fit roster; common-cap coverage excludes optional 2H-only visit. Timing is producer telemetry, not independent instrumentation.',
        sizes=gradebook)


def synthetic_pack(data,raw,reject):
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    with TemporaryDirectory(prefix='l19-cold-synthetic-') as name, \
          patch.multiple(sys.modules[__name__],TEST_LENGTHS=(3,),WIDTH=9,PAIRED_N=2):
        root=Path(name); p=root/'artifacts/L19'; bank=p/'data'; held=p/'held'; fits=p/'fits'
        bank.mkdir(parents=True);held.mkdir();fits.mkdir();(p/'native-eval').mkdir()
        producer=root/'experiments/L19';producer.mkdir(parents=True)
        for path in ('l19_data.py','plan.md','l19_eval.py','l19_infer.py'):
            (producer/path).write_text('only a synthetic test descriptor\n')
        reg=bank/'registration.json'
        reg.write_text(json.dumps(dict(N=9,plans={'train':[TRAIN_LENGTHS,8,1],'held':[[3],2,2]},
            generator_sha=prev.seal(producer/'l19_data.py'),plan_sha=prev.seal(producer/'plan.md'),
            first_held_depends_on_selector=True, development={'train':{},'dev':{}})))
        lock=prev.seal(reg); choose=p/'selection.json'; term={}
        for m,t,s in product(MODELS,TRAIN_LENGTHS,SEEDS):
            key=f'{m}-T{t}-s{s}'; f=fits/f'{key}.pt'; receipt=f.with_suffix('.json')
            f.write_text(key); receipt.write_text(json.dumps({'weights_sha':prev.seal(f)}))
            term[key]=dict(receipt=str(receipt.relative_to(p)),sha=prev.seal(receipt),
                            weights=str(f.relative_to(p)),weights_sha=prev.seal(f))
        tc=p/'timing.json';tc.write_text('{}')
        choose.write_text(json.dumps(dict(preheld_data_seal=lock,not_materialized_before_policy=True,terminal_receipts=term,
            main_caps=COMMON_CAPS,test_exact_twoH=True,source_sha=prev.seal(producer/'l19_eval.py'),
            infer_sha=prev.seal(producer/'l19_infer.py'),timing_shas={tc.name:prev.seal(tc)})))
        q=prev.seal(choose); ip=bank/'held-H3.npz'; np.savez_compressed(ip,**data)
        (bank/'held-receipt.json').write_text(json.dumps(dict(preheld_data_seal=lock,selector_sha=q,
            manifest={'3':{'sha':prev.seal(ip),'pairs':2,'ambient':9,'active':7,'excluded':0,'earlier_allowlist':{}}})))
        stops={}
        for m,t,s in product(MODELS,TRAIN_LENGTHS,SEEDS):
            key=f'{m}-T{t}-s{s}'; path=held/(row_name(m,t,s,3)+'.npz'); sibling=path.with_suffix('.json')
            np.savez_compressed(path,**raw)
            tape={} if m=='strm' else {'0':hashlib.sha256(str(s).encode()).hexdigest()}
            clock=dict(start_sha=tape,active_start_sha=tape,physical_module_calls=320,batch=2,microsteps=160,
                n_chains=1,compact=False,physical_site_width=9,actual_alpha={'strm':0.,'attention':64.,'pairs':48.}[m],
                timing_kind='one continued max-cap trace, instrumentation included',recorded_output_ties=0,
                cpu_s=1.,wall_s=1.1,mean_cpu_ms=250.)
            rec=dict(raw_sha=prev.seal(path),weights_sha=term[key]['weights_sha'],selection_sha=q,
                     method=m,Htrain=t,seed=s,H=3,K=list(caps_for(3)),clock=clock,one_start_no_analytic_check=True)
            sibling.write_text(json.dumps(rec))
            done=held/f'done-{key}.json'
            done.write_text(json.dumps(dict(selection_sha=q,actors={sibling.name:prev.seal(sibling)})))
            stops[key]=prev.seal(done)
        (p/'native-eval/main-native-complete.json').write_text(json.dumps(dict(selector=q,stamps=stops)))
        book=grade(root,q,4)
        req(book['graded_binary_witnesses'] == 108*len(caps_for(3)) and
            book['num_raw_traces'] == book['num_actors'] == 27,'synthetic end-to-end roster shape')
        tamper=dict(rec,clock=dict(clock,start_sha={'0':'0'*64},active_start_sha={'0':'0'*64}))
        reject(lambda: clock_check(tamper,m,t,s,3,{(3,s):(2,tape)}),'Gaussian mismatch')
        with path.open('ab') as out:
            out.write(b'hash does not match selector')
        reject(lambda: grade(root,q,0),'bytes differ')


def test_fixture():
    # Same finite pair family at H=3, with two inactive but observed anchors (N=9).
    a0 = np.zeros((3,9),dtype=np.int8)
    a0[1,[0,3,4]] = a0[0,[0,1,5]] = a0[2,[1,2,6]] = 1
    p0 = np.array([-1,-1,-1,1,0,0,1,1,0],dtype=np.int8)
    b0 = np.array([[1,1,0],[1,0,0]],dtype=np.int8)
    y0 = np.array([[0,1,0,1,0,0,1,1,0],[1,0,1,1,0,0,1,1,0]],dtype=np.int8)
    row=[2,0,1]; v=[7,3,5,0,4,8,2,6,1]
    a,p,b,y = np.stack((a0,a0[row][:,v])),np.stack((p0,p0[v])),np.stack((b0,b0[:,row])),np.stack((y0,y0[:,v]))
    order=np.stack((np.arange(3),np.argsort(v)[:3]))
    ids=np.array([[prev.named_digest(a[i],b[i,j],p[i]) for j in range(2)] for i in range(2)])
    sk=np.array([prev.named_digest(a[i],np.zeros(3,dtype=np.int8),(p[i]<0).astype(np.int8)) for i in range(2)])
    named=np.array([active_name(a[i],p[i]) for i in range(2)])
    data=dict(A=a,b=b,known=p,order=order,truth=y,root=np.array([1,2]),ids=ids,skeleton=sk,named=named)
    site,truth = qualify(data,3,9,2,l19_named_identity,'synthetic')
    changed_inert=p[0].copy();changed_inert[8]^=1
    req(active_name(a[0,:,:7],p[0,:7]) == active_name(a[0],changed_inert) == named[0],
        'adding/changing only inert observed sites changed the n-independent key')
    caps=caps_for(3)
    bits=np.repeat(truth[:,:,None],len(caps),axis=2).astype(np.uint8)
    bad=bits.copy(); k=caps.index(2*3); j=caps.index(64)
    # Only extra 2H succeeds fully on geometry 0; a different geometry's far bit can stay correct when prefix breaks at root.
    bad[0,0,np.arange(len(caps)) != k,order[0,2]] ^= 1
    bad[1,1,j,order[1,0]] ^= 1
    g=measure(data,site,truth,dict(bits=bad,ids=ids,caps=np.asarray(caps)),caps,'synthetic')
    row0=span(g['whole'][:1],caps)
    req(row0['any_common_count'] == 0 and row0['any_recorded_count'] == 1, '2H leaked into common support')
    req(g['far'][1,j] and not g['whole'][1,j] and g['prefix'][1,j] == 0, 'far confused with whole/prefix')
    r=aggregate({key:g for key in product(MODELS,TRAIN_LENGTHS,SEEDS)},3,caps,16)
    csv0=render_csv({'3':r}); csv_rows=list(csv.DictReader(io.StringIO(csv0)))
    req(len(csv_rows) == 36*len(caps) and sum(x['panel']=='main' for x in csv_rows) == 27*len(caps) and
        all(x['seed'].isdigit() for x in csv_rows if x['panel']=='main'), 'missing plot-compatible main rows')
    for x in r['paired_contrasts'].values():
        req(np.count_nonzero(x['whole']['fixed_fit_paired_geometry_pointwise_95_pc_pp']) == 0,'clone pairing differs')

    def reject(f, message):
        try:
            f()
        except ValueError as exc:
            req(message in str(exc), f'unexpected negative guard: {exc}')
        else:
            raise ValueError(f'negative fixture escaped: {message}')

    ghost = bad.copy(); ghost[0,0,k,8] ^= 1
    active = a.copy(); active[0,0,5] = 0; active[0,0,4] = 1
    stored = y.copy(); stored[0,1,2] ^= 1
    reject(lambda: qualify(dict(data,A=active),3,9,2,e18_named_identity,'synthetic'),'pin or active')
    reject(lambda: qualify(dict(data,truth=stored),3,9,2,e18_named_identity,'synthetic'),'stored truth')
    reject(lambda: qualify(dict(data,named=named[::-1]),3,9,2,l19_named_identity,'synthetic'),'ghost-insensitive key')
    reject(lambda: measure(data,site,truth,dict(bits=ghost,ids=ids,caps=np.asarray(caps)),caps,'synthetic'),'known pin')
    reject(lambda: measure(data,site,truth,dict(bits=bad,ids=ids[::-1],caps=np.asarray(caps)),caps,'synthetic'),'case/view order')
    reject(lambda: measure(data,site,truth,dict(bits=bad,ids=ids,caps=np.asarray(caps)[::-1]),caps,'synthetic'),'wrong cap order')
    synthetic_pack(data,dict(bits=bad,ids=ids,caps=np.asarray(caps)),reject)
    print('Synthetic L19 passed: inert pins, 27 sealed actors/1,080 boards, plot schema, 2H/common-cap split and eight negative controls.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test',action='store_true')
    group.add_argument('--selection-sha')
    p.add_argument('--bootstrap',type=int,default=2000)
    opts=p.parse_args()
    if opts.self_test:
        test_fixture()
    else:
        req(prev.HEX.fullmatch(opts.selection_sha) and 0 <= opts.bootstrap <= 20_000, 'invalid release digest/bootstrap count')
        proof=grade(opts.root,opts.selection_sha,opts.bootstrap)
        private=opts.root/'artifacts/L19'
        out=private/'cold-held-main.json'
        prev.write_new(out,json.dumps(proof,indent=2,sort_keys=True,allow_nan=False)+'\n')
        s=private/'cold-held-main-counts.csv';prev.write_new(s,render_csv(proof['sizes']))
        print(f'{proof["graded_binary_witnesses"]} verified boards; {out.name} {prev.seal(out)}; {s.name} {prev.seal(s)}')
