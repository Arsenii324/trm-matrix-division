"""Independent, NumPy-only audit of sealed E18 finite paired path bit outputs.

Run only after explicit release of the final selector digest and all 54 traces.
`--self-test` uses an in-memory synthetic fixture, not project data.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
from itertools import combinations, product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LENGTHS = (12, 24, 64)
MODELS = ('strm', 'attention', 'pairs')
KINDS = ('frozen', 'tuned')
SEEDS = (11, 29, 53)
CAPS = (8, 16, 24, 32, 48, 64, 96, 128)
N_PAIRS = 192
ALPHAS = {'strm': 0., 'attention': 64., 'pairs': 32.}
HEX = re.compile(r'[0-9a-f]{64}\Z')
INPUT_KEYS = ('A', 'b', 'known', 'order', 'truth', 'root', 'ids', 'skeleton')


def req(ok, why):
    if not ok:
        raise ValueError(why)


def seal(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def receipt(path, expected=None):
    body = path.read_bytes()
    sha = hashlib.sha256(body).hexdigest()
    req(expected is None or sha == expected, f'{path.name}: receipt hash differs')
    return json.loads(body), sha


def load_npz(path, expected, keys):
    blob = path.read_bytes()
    req(hashlib.sha256(blob).hexdigest() == expected, f'{path.name}: bytes differ')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        req(set(keys).issubset(archive.files), f'{path.name}: missing array')
        return {key: archive[key] for key in keys}


def named_digest(rows, rhs, pins):
    # Digest wire format defined by the signed/unsigned input register, not a solver.
    sha = hashlib.sha256()
    sha.update(len(pins).to_bytes(4, 'little') + len(rows).to_bytes(4, 'little'))
    sha.update(pins.tobytes())
    for row, bit in sorted((row.tobytes(), int(bit)) for row, bit in zip(rows, rhs, strict=True)):
        sha.update(row + bytes([bit]))
    return sha.hexdigest()


def walk_path(sites, known, rhs):
    """Derive root, order and both forced witnesses without any archived labels."""
    h = len(sites)
    free = [tuple(int(v) for v in row if known[v] < 0) for row in sites]
    roots = [r for r, group in enumerate(free) if len(group) == 1]
    req(len(roots) == 1 and all(len(g) in (1, 2) for g in free), 'not one anchored path')
    root = roots[0]
    var = free[root][0]
    adjacency = [[] for _ in known]
    for r, group in enumerate(free):
        for v in group:
            adjacency[v].append(r)
    witnesses = np.tile(known, (2, 1))
    order, seen_rows, seen_vars = [], set(), set()
    row = root
    while True:
        req(row not in seen_rows and var not in seen_vars, 'cyclic or repeated step')
        seen_rows.add(row)
        seen_vars.add(var)
        order.append(var)
        other = [v for v in sites[row] if v != var]
        req((witnesses[:, other] >= 0).all(), 'row is not a degree-one step')
        witnesses[:, var] = rhs[:, row] ^ witnesses[:, other[0]] ^ witnesses[:, other[1]]
        next_rows = [r for r in adjacency[var] if r not in seen_rows]
        req(len(next_rows) <= 1, 'branch is not a single path')
        if not next_rows:
            break
        row = next_rows[0]
        other_free = [v for v in free[row] if v != var]
        req(len(other_free) == 1, 'unanchored or duplicated successor')
        var = other_free[0]
    req(len(order) == len(seen_rows) == h and (witnesses >= 0).all(), 'disconnected path')
    return root, np.asarray(order), witnesses


def parity_ok(bits, sites, rhs):
    # Independent parity of the three actual sites of each row. Spatial axis
    # remains distinct from the example, view and physical-visit axes.
    triples = np.take_along_axis(bits[:, :, :, None, :], sites[:, None, None, :, :], axis=-1)
    return (np.bitwise_xor.reduce(triples, axis=-1) == rhs[:, :, None, :]).all(-1)


def qualify(data, h, q, label):
    a, b, pins, order, truth, root, ids, skeleton = (data[key] for key in INPUT_KEYS)
    n = 2 * h + 1
    req((a.shape, b.shape, pins.shape, order.shape, truth.shape, root.shape, ids.shape, skeleton.shape) ==
        ((q, h, n), (q, 2, h), (q, n), (q, h), (q, 2, n), (q,), (q, 2), (q,)), f'{label}: data shapes')
    req(all(x.dtype == np.int8 for x in (a, b, pins, truth)) and
        all(np.issubdtype(x.dtype, np.integer) for x in (order, root)), f'{label}: input dtype')
    req(all(np.isin(x, (0, 1)).all() for x in (a, b, truth)) and
        np.isin(pins, (-1, 0, 1)).all(), f'{label}: raw domain')
    req(((pins < 0).sum(-1) == h).all() and (a.sum(-1) == 3).all() and
        (a.sum(1)[pins >= 0] == 1).all(), f'{label}: arity, pinned width or reused observed anchor')
    req(ids.dtype.kind == skeleton.dtype.kind == 'U' and
        all(HEX.fullmatch(t) for t in (*ids.ravel(), *skeleton)), f'{label}: malformed ID')
    req(len(set(ids.ravel())) == 2 * q and len(set(skeleton)) == q, f'{label}: duplicate ID or skeleton')
    sites = np.nonzero(a)[-1].reshape(q, h, 3)
    derived = np.empty_like(truth)
    for i, site in enumerate(sites):
        prefix = f'{label}: geometry {i}'
        try:
            r, o, y = walk_path(site, pins[i], b[i])
        except ValueError as exc:
            raise ValueError(f'{prefix}: {exc}') from exc
        req(root[i] == r and np.array_equal(order[i], o), f'{prefix}: root/order disagree with incidence')
        req(np.array_equal(np.flatnonzero(b[i, 0] != b[i, 1]), [r]), f'{prefix}: not exactly a root edit')
        req(np.array_equal(y[0] != y[1], pins[i] < 0), f'{prefix}: edit did not flip exactly all free sites')
        req(np.array_equal(y, truth[i]), f'{prefix}: stored truth mismatch')
        req(named_digest(a[i], np.zeros(h, dtype=np.int8), (pins[i] < 0).astype(np.int8)) == skeleton[i] and
            all(named_digest(a[i], b[i, v], pins[i]) == ids[i, v] for v in range(2)), f'{prefix}: ID mismatch')
        derived[i] = y
    req(parity_ok(derived[:, :, None], sites, b).all(), f'{label}: independent truth parity failure')
    return sites, derived


def cell(data, sites, truth, actor, caps, label):
    bits, ids, clock = (actor[key] for key in ('bits', 'ids', 'caps'))
    pins, order, rhs = (data[key] for key in ('known', 'order', 'b'))
    q, n = pins.shape
    req(bits.dtype == np.uint8 and bits.shape == (q, 2, len(caps), n) and (bits <= 1).all(),
        f'{label}: raw bit dtype, domain or dimensions')
    req(ids.dtype.kind == 'U' and np.array_equal(ids, data['ids']), f'{label}: case/view order or IDs changed')
    req(np.issubdtype(clock.dtype, np.integer) and np.array_equal(clock, caps), f'{label}: wrong cap order')
    req(((pins[:, None, None] < 0) | (bits == pins[:, None, None])).all(), f'{label}: known pin changed')
    legal = parity_ok(bits, sites, rhs)
    equal = bits == truth[:, :, None, :]
    req(np.array_equal(legal, equal.all(-1)), f'{label}: whole witness scoring disagreement')
    correct = np.take_along_axis(equal, order[:, None, None, :], axis=-1)
    ordered = np.take_along_axis(bits, order[:, None, None, :], axis=-1)
    both_path = correct.all(1)
    both_full = legal.all(1)
    req(np.array_equal(both_full, both_path.all(-1)), f'{label}: free-path/whole disagreement')
    return dict(whole=both_full, far=both_path[..., -1], path=both_path, full_by_view=legal,
                far_by_view=correct[..., -1], flip_path=ordered[:, 0] != ordered[:, 1])


def transitions(q, caps):
    a, b = q[:, caps.index(64)], q[:, caps.index(128)]
    hit = q.any(-1)
    first = np.where(hit, q.argmax(-1), len(caps))
    hist = np.bincount(first, minlength=len(caps) + 1)
    return dict(lost_K64_to_K128=int((a & ~b).sum()), gained_K64_to_K128=int((~a & b).sum()),
                any_recorded_cap=int(hit.sum()), first_recorded_cap=hist[:-1].tolist(),
                censored_through_K128=int(hist[-1]))


def counts(measures, caps):
    return dict(
        both_full=measures['whole'].sum(0).tolist(), both_far=measures['far'].sum(0).tolist(),
        both_correct_by_distance=measures['path'].sum(0).tolist(),
        flipped_by_distance=measures['flip_path'].sum(0).tolist(),
        full_by_view=measures['full_by_view'].sum(0).tolist(), far_by_view=measures['far_by_view'].sum(0).tolist(),
        full_transitions=transitions(measures['whole'], caps), far_transitions=transitions(measures['far'], caps),
    )


def compare(cells, h, bootstrap):
    paired = [(('tuned', m), ('frozen', m)) for m in MODELS]
    paired += [(('tuned', a), ('tuned', b)) for a, b in combinations(MODELS, 2)]
    r = np.random.default_rng(np.random.SeedSequence([62081729, h]))
    indices = r.integers(0, N_PAIRS, size=(bootstrap, N_PAIRS), dtype=np.int16)
    matrix = {}
    for a, b in paired:
        name = f'{"-".join(a)} minus {"-".join(b)}'
        row = {}
        for kind in ('whole', 'far'):
            delta = np.stack([cells[*a, s][kind].astype(np.int8) - cells[*b, s][kind] for s in SEEDS])
            per_geom = delta.mean(0)
            record = dict(delta_counts=delta.sum((0, 1)).tolist(), delta_pp=(100 * per_geom.mean(0)).tolist(),
                          gains=(delta > 0).sum((0, 1)).tolist(), losses=(delta < 0).sum((0, 1)).tolist())
            if bootstrap:
                means = np.concatenate([per_geom[i].mean(1) for i in np.array_split(indices, 1 + bootstrap // 128)])
                record['fixed_fit_paired_geometry_pointwise_95_pc_pp'] = (100 * np.quantile(means, [.025, .975], axis=0)).T.tolist()
            row[kind] = record
        matrix[name] = row
    return matrix


def tag(k, m, s, h):
    return f'{k}-{m}-s{s}-H{h}'


def owned_path(root, value):
    rel = Path(value)
    req(not rel.is_absolute() and '..' not in rel.parts, 'artifact receipt has unsafe relative path')
    path = root / rel
    req(path.resolve().is_relative_to(root.resolve()) and path.is_file(), f'{rel.name}: missing/out-of-scope artifact')
    return path


def verify_clock(rec, kind, method, seed, h, starts):
    c = rec['clock']
    expect_batches = math.ceil(N_PAIRS / 8)
    required_alpha = ALPHAS[method] * rec['alpha_multiplier'] * (.5 if method == 'pairs' and rec['profile'] == 'alternate' else 1.)
    req(rec['actual_one_chain_no_restarts'] is True and c['includes_input_and_return_forward'] is True
        and c['statically_sized_tape_call'] is False and c['n_independent_starts_per_view'] == 1,
        'not a one-trajectory tape from one start')
    req(c['batchsize'] == 8 and c['batches_per_view'] == expect_batches and
        c['actual_module_calls'] == 2 * expect_batches * CAPS[-1] and c['step_size'] == required_alpha,
        'raw runner changed physical batch, cap or alpha')
    req(all(math.isfinite(c[k]) and c[k] > 0 for k in ('cpu_s', 'wall_s')) and
        isinstance(c['output_ties'], int) and 0 <= c['output_ties'] <= N_PAIRS * 2 * len(CAPS) * h,
        'invalid time or tie telemetry')
    tape = c['starts']
    if method == 'strm':
        req(tape == {}, 'STRM changed its fixed-start scheme')
    else:
        req(set(tape) == {str(j) for j in range(expect_batches)} and all(HEX.fullmatch(v) for v in tape.values()),
            'Gaussian start tape is incomplete')
        req(tape == starts.setdefault((seed, h), tape), f'{kind}-{method}: Gaussian start changed between policies/EBR forms')


def verify_custody(root, selector_sha):
    private = root / 'artifacts/E18'
    d, held = private / 'data', private / 'held'
    selector, _ = receipt(private / 'selection.json', selector_sha)
    register, register_sha = receipt(d / 'registration.json', selector['registration'])
    rel, release_sha = receipt(d / 'held-receipt.json')
    req(selector['no_held_inputs_before_choices'] is True and rel['registration'] == register_sha
        and rel['selector_sha'] == selector_sha, 'held release not bound to pre-held selector')
    req(tuple(register['lengths']) == LENGTHS and register['count']['held'] == N_PAIRS and
        set(rel['manifest']) == {str(h) for h in LENGTHS}, 'released dimensions changed')
    original, original_sha = receipt(private / 'original-parents.json', selector['frozen_parents'])
    req(set(original) == {f'{m}-{s}' for m, s in product(MODELS, SEEDS)}, 'frozen parent roster mismatch')
    clocks = selector['time_comparison_book']
    req(seal(owned_path(private, clocks['receipt_path'])) == clocks['sha'], 'prospective timing receipt hash differs')
    for rr in selector['terminal_dev_receipts'].values():
        req(seal(owned_path(private, rr['path'])) == rr['sha'], 'pre-registered dev receipt hash differs')
    choices = selector['fit_choices']
    req(set(choices) == set(MODELS), 'selector method roster mismatch')
    for m in MODELS:
        choice = choices[m]
        req(choice['updates'] in (192, 384) and choice['alpha_multiplier'] in ((1.0,) if m == 'strm' else (.5, 1., 1.5))
            and choice['profile'] in ('short', 'reach', 'credit', 'alternate', 'ramp-all', 'ramp-prefix')
            and set(choice['exit_caps']) == {str(h) for h in LENGTHS} and all(k in CAPS for k in choice['exit_caps'].values())
            and set(choice['weights']) == {str(s) for s in SEEDS}, f'{m}: invalid selected recipe')
        for s in SEEDS:
            tuned = choice['weights'][str(s)]
            frozen = original[f'{m}-{s}']
            req(seal(owned_path(private, tuned['checkpoint'])) == tuned['sha'] and
                seal(owned_path(root, frozen['path'])) == frozen['sha'], f'{m}-s{s}: selected or parent checkpoint differs')
    terminal, terminal_sha = {}, {}
    for s in SEEDS:
        finished, terminal_sha[str(s)] = receipt(held / f'done-s{s}.json')
        req(finished['selection_sha'] == selector_sha and finished['one_cpu'] is True and
            finished['platform'] == 'darwin' and finished['no_grade_from_inference'] is True,
            f's{s}: not the complete native no-grade producer')
        req(set(finished['actors']) == {tag(k, m, s, h) + '.json' for k, m, h in product(KINDS, MODELS, LENGTHS)},
            f's{s}: incomplete seed roster')
        terminal.update(finished['actors'])
    actors, starts = {}, {}
    for h in LENGTHS:
        item = rel['manifest'][str(h)]
        req(item['n'] == 2 * h + 1 and item['n_pairs'] == N_PAIRS and HEX.fullmatch(item['sha']), 'input release metadata')
        for k, m, s in product(KINDS, MODELS, SEEDS):
            name = tag(k, m, s, h)
            raw = held / f'{name}.npz'
            sibling = raw.with_suffix('.json')
            rec, digest = receipt(sibling, terminal[sibling.name])
            req(rec['selection_sha'] == selector_sha and
                (rec['model'], rec['method'], rec['seed'], rec['H']) == (k, m, s, h) and
                all(HEX.fullmatch(rec[x]) for x in ('raw_sha', 'weights_sha')),
                f'{name}: actor receipt does not bind selection/raw/weights')
            req(raw.is_file(), f'{name}: trace not yet sealed')
            if k == 'frozen':
                expected = ('reach', 1., original[f'{m}-{s}']['sha'])
            else:
                c = choices[m]
                expected = (c['profile'], c['alpha_multiplier'], c['weights'][str(s)]['sha'])
                req(expected[-1] != original[f'{m}-{s}']['sha'], f'{name}: tuned checkpoint is identical to frozen bytes')
            req((rec['profile'], rec['alpha_multiplier'], rec['weights_sha']) == expected,
                f'{name}: actor differs from chosen recipe/sha')
            verify_clock(rec, k, m, s, h, starts)
            actors[name] = (raw, rec, digest)
    return private, rel, (register_sha, release_sha, original_sha, terminal_sha), actors, choices, clocks


def selected_returns(h, summary, choices, clocks):
    pool = lambda k, m: summary[f'{k}-{m}-spooled-fixed-seeds']
    fixed = lambda row, at: dict(paired_n=row['paired_n'], both_full=row['both_full'][CAPS.index(at)],
                                 both_far=row['both_far'][CAPS.index(at)], K=at)
    exits, times = {}, {}
    for m, c in choices.items():
        k = c['exit_caps'][str(h)]
        exits[m] = dict(tuned=fixed(pool('tuned', m), k), frozen_at_same_K=fixed(pool('frozen', m), k))
    budgets = clocks['batch8_common_budget'][str(h)]
    for label, budget in budgets.items():
        keys = {f'{k}-{m}' for k, m in product(KINDS, MODELS)}
        policy = budget['measured_cap_per_actor']
        req(set(policy) == keys and all(k in (0, *CAPS) for k in policy.values()) and
            math.isfinite(budget['target_ms_per_return']) and budget['target_ms_per_return'] > 0,
            'invalid predeclared common-time budget')
        rows = {f'{k}-{m}': fixed(pool(k, m), policy[f'{k}-{m}']) if policy[f'{k}-{m}'] else
                dict(K=0, no_tested_cap_within_time=True) for k, m in product(KINDS, MODELS)}
        times[label] = dict(target_ms_per_return=budget['target_ms_per_return'], actors=rows)
    return exits, times


def render_csv(sizes):
    stream = io.StringIO(newline='')
    w = csv.writer(stream, lineterminator='\n')
    w.writerow(('H', 'method', 'policy', 'seed', 'K', 'paired_n', 'both_full_n', 'both_far_n', 'both_full_pct', 'both_far_pct'))
    for h in LENGTHS:
        for k, m, s in product(KINDS, MODELS, (*SEEDS, 'pooled-fixed-seeds')):
            r = sizes[str(h)]['actors'][f'{k}-{m}-s{s}']
            n = r['paired_n']
            for cap, all_bits, far in zip(CAPS, r['both_full'], r['both_far'], strict=True):
                w.writerow((h, m, k, s, cap, n, all_bits, far, f'{100 * all_bits / n:.6f}', f'{100 * far / n:.6f}'))
    return stream.getvalue()


def grade(root, selector_sha, bootstrap):
    private, release, custody, actors, choices, clocks = verify_custody(root, selector_sha)
    result, total = {}, 0
    for h in LENGTHS:
        src = release['manifest'][str(h)]['sha']
        data = load_npz(private / f'data/held-H{h}.npz', src, INPUT_KEYS)
        sites, truth = qualify(data, h, N_PAIRS, f'H{h} held')
        scores, summary = {}, {}
        for k, m, s in product(KINDS, MODELS, SEEDS):
            name = tag(k, m, s, h)
            raw, r, digest = actors[name]
            x = load_npz(raw, r['raw_sha'], ('bits', 'ids', 'caps'))
            g = cell(data, sites, truth, x, CAPS, name)
            scores[k, m, s] = g
            summary[f'{k}-{m}-s{s}'] = dict(counts(g, CAPS), paired_n=N_PAIRS, actor_receipt_sha=digest,
                raw_sha=r['raw_sha'], weights_sha=r['weights_sha'], step_size=r['clock']['step_size'],
                output_ties=r['clock']['output_ties'], score_telemetry_cpu_s=r['clock']['cpu_s'],
                score_telemetry_wall_s=r['clock']['wall_s'], actual_module_calls=r['clock']['actual_module_calls'])
            total += N_PAIRS * 2 * len(CAPS)
        for k, m in product(KINDS, MODELS):
            gg = {key: np.concatenate([scores[k, m, s][key] for s in SEEDS]) for key in scores[k, m, SEEDS[0]]}
            summary[f'{k}-{m}-spooled-fixed-seeds'] = dict(counts(gg, CAPS), paired_n=N_PAIRS * len(SEEDS))
        exits, times = selected_returns(h, summary, choices, clocks)
        result[str(h)] = dict(input_sha=src, n_variables=2 * h + 1, independent_geometries=N_PAIRS,
            actors=summary, paired_contrasts=compare(scores, h, bootstrap), dev_locked_exit=exits, dev_locked_batch8_time=times)
    register_sha, release_sha, original_sha, terminal_sha = custody
    return dict(protocol='E18 cold finite path regrade', selector_sha=selector_sha, registration_sha=register_sha,
                held_release_sha=release_sha, original_parents_sha=original_sha, done_seed_sha=terminal_sha,
                frozen_timing_receipt_sha=clocks['sha'], grader_sha=seal(Path(__file__)),
                backend=f'NumPy {np.__version__}', actors_files=len(actors), physical_caps=CAPS, seeds=SEEDS,
                independently_graded_witnesses=total, geometry_bootstrap_reps=bootstrap,
                bootstrap_scope='paired within H across geometries, fixed fitted seeds; pointwise, not simultaneous',
                earliest_scope='only recorded physical caps; a missed first success between captures is not ruled out',
                trust_boundary='independent bits/IDs/geometry and sealed identities/time policy; continuous trajectory, start and timing metadata are producer receipts, not an instrumented re-run', sizes=result)


def write_new(path, body):
    if path.exists():
        req(path.read_text() == body, f'{path.name}: existing proof differs; do not overwrite')
        return
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.part')
    owned = False
    try:
        with tmp.open('x') as f:
            owned = True
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)  # Atomic, and cannot overwrite a grader's previous proof.
    finally:
        if owned:
            tmp.unlink(missing_ok=True)


def synthetic_package(data, raw, reject):
    import sys
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    with TemporaryDirectory(prefix='e18-cold-synthetic-') as name, \
            patch.multiple(sys.modules[__name__], LENGTHS=(3,), N_PAIRS=2):
        project = Path(name)
        p = project / 'artifacts/E18'
        d, held = p / 'data', p / 'held'
        d.mkdir(parents=True)
        held.mkdir()
        reg = d / 'registration.json'
        reg.write_text(json.dumps({'lengths': [3], 'count': {'held': 2}}))
        parents, choices = {}, {}
        (p / 'runs').mkdir()
        for m in MODELS:
            weights = {}
            for s in SEEDS:
                f = p / 'runs' / f'frozen-{m}-{s}.pt'
                f.write_text(f'frozen-{m}-{s}')
                parents[f'{m}-{s}'] = dict(path=str(f.relative_to(project)), sha=seal(f))
                f = p / 'runs' / f'tuned-{m}-{s}.pt'
                f.write_text(f'tuned-{m}-{s}')
                weights[str(s)] = dict(checkpoint=str(f.relative_to(p)), sha=seal(f))
            choices[m] = dict(profile='reach', updates=192, alpha_multiplier=1., exit_caps={'3': 64}, weights=weights)
        orig = p / 'original-parents.json'
        orig.write_text(json.dumps(parents))
        timed = p / 'clock.json'
        timed.write_text('{}')
        dev = p / 'dev.json'
        dev.write_text('{}')
        sel = p / 'selection.json'
        budget = dict(target_ms_per_return=1., measured_cap_per_actor={f'{k}-{m}': 64 for k, m in product(KINDS, MODELS)})
        sel.write_text(json.dumps(dict(registration=seal(reg), no_held_inputs_before_choices=True,
            frozen_parents=seal(orig), terminal_dev_receipts={'fixture': {'path': dev.name, 'sha': seal(dev)}},
            time_comparison_book=dict(receipt_path=timed.name, sha=seal(timed), batch8_common_budget={'3': {'64': budget}}),
            fit_choices=choices)))
        sd = seal(sel)
        ip = d / 'held-H3.npz'
        np.savez_compressed(ip, **data)
        (d / 'held-receipt.json').write_text(json.dumps(dict(registration=seal(reg), selector_sha=sd,
            manifest={'3': {'sha': seal(ip), 'n': 7, 'n_pairs': 2}})))
        terminal = {s: {} for s in SEEDS}
        for k, m, s in product(KINDS, MODELS, SEEDS):
            f = held / (tag(k, m, s, 3) + '.npz')
            np.savez_compressed(f, **raw)
            wd = parents[f'{m}-{s}']['sha'] if k == 'frozen' else choices[m]['weights'][str(s)]['sha']
            clock = dict(batchsize=8, batches_per_view=1, actual_module_calls=256, step_size=ALPHAS[m],
                includes_input_and_return_forward=True, statically_sized_tape_call=False, n_independent_starts_per_view=1,
                output_ties=0, cpu_s=1., wall_s=1., starts={} if m == 'strm' else {'0': hashlib.sha256(str(s).encode()).hexdigest()})
            r = f.with_suffix('.json')
            r.write_text(json.dumps(dict(raw_sha=seal(f), weights_sha=wd, selection_sha=sd, actual_one_chain_no_restarts=True,
                model=k, method=m, seed=s, H=3, profile='reach', alpha_multiplier=1., clock=clock)))
            terminal[s][r.name] = seal(r)
        for s in SEEDS:
            (held / f'done-s{s}.json').write_text(json.dumps(dict(selection_sha=sd, one_cpu=True, platform='darwin',
                no_grade_from_inference=True, actors=terminal[s])))
        report = grade(project, sd, 32)
        req(report['independently_graded_witnesses'] == 576 and report['actors_files'] == 18, 'fixture totals')
        req(len(render_csv(report['sizes']).splitlines()) == 193, 'CSV omits a paired comparison')
        c = report['sizes']['3']['paired_contrasts']['tuned-strm minus frozen-strm']['whole']
        req(c['delta_counts'] == [0] * len(CAPS) and np.count_nonzero(c['fixed_fit_paired_geometry_pointwise_95_pc_pp']) == 0,
            'identical paired bootstrap not exactly zero')
        req(report['sizes']['3']['dev_locked_batch8_time']['64']['actors']['tuned-strm']['both_full'] == 3,
            'time-policy output grades the wrong cap')
        broken = json.loads(r.read_text())
        broken['clock']['starts']['0'] = '0' * 64
        reject(lambda: verify_clock(broken, 'tuned', m, s, 3, {(s, 3): clock['starts']}), 'start changed')
        with f.open('ab') as out:
            out.write(b'not the registered file')
        reject(lambda: grade(project, sd, 0), 'bytes differ')


def self_test():
    a = np.array([[0, 1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0, 0],
                  [1, 1, 0, 0, 0, 0, 1]], dtype=np.int8)
    p = np.array([-1, -1, -1, 1, 0, 0, 1], dtype=np.int8)
    b = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int8)
    y = np.array([[0, 1, 0, 1, 0, 0, 1], [1, 0, 1, 1, 0, 0, 1]], dtype=np.int8)
    v = [3, 5, 0, 4, 6, 2, 1]  # Case two has independent named-variable and row perms.
    t = [2, 1, 0]
    a, p = np.stack((a, a[t][:, v])), np.stack((p, p[v]))
    b, y = np.stack((b, b[:, t])), np.stack((y, y[:, v]))
    o = np.stack((np.arange(3), np.argsort(v)[:3]))
    ids = np.array([[named_digest(a[i], b[i, view], p[i]) for view in range(2)] for i in range(2)])
    sk = np.array([named_digest(a[i], np.zeros(3, dtype=np.int8), (p[i] < 0).astype(np.int8)) for i in range(2)])
    data = dict(A=a, b=b, known=p, order=o, truth=y, root=np.array([1, 1]), ids=ids, skeleton=sk)
    sites, truth = qualify(data, 3, 2, 'synthetic')
    bits = np.repeat(truth[:, :, None], len(CAPS), axis=2).astype(np.uint8)
    bits[0, 1, 0, o[0, 2]] ^= 1       # Wrong far bit in just one member.
    bits[1, 0, 5, o[1, 0]] ^= 1       # Whole invalid, far still right at K64.
    raw = dict(bits=bits, caps=np.array(CAPS), ids=ids)
    g = cell(data, sites, truth, raw, CAPS, 'synthetic')
    want = np.ones((2, len(CAPS)), dtype=bool)
    want[0, 0] = want[1, 5] = False
    req(np.array_equal(g['whole'], want) and np.array_equal(g['far'][0], want[0]) and g['far'][1].all(), 'bad fixtures')
    req(counts(g, CAPS)['full_transitions']['gained_K64_to_K128'] == 1, 'transition or cap indexing bug')
    # Distinct scalar path through actual rows cross-checks vectorized XOR indexing.
    for i, view, at in product(range(2), range(2), range(len(CAPS))):
        eq = [sum(int(bits[i, view, at, n]) for n in np.where(row)[0]) % 2 for row in a[i]]
        req(bool(g['full_by_view'][i, view, at]) == np.array_equal(eq, b[i, view]), 'scalar parity differs')

    def reject(fn, message):
        try:
            fn()
        except ValueError as exc:
            req(message in str(exc), f'wrong guard: {exc}')
        else:
            raise ValueError(f'negative control escaped: {message}')

    corrupt = bits.copy()
    corrupt[0, 0, 0, 3] ^= 1
    bad_y = y.copy()
    bad_y[0, 0, 0] ^= 1
    reject(lambda: cell(data, sites, truth, dict(raw, bits=corrupt), CAPS, 'synthetic'), 'known pin changed')
    reject(lambda: cell(data, sites, truth, dict(raw, ids=ids[:, ::-1]), CAPS, 'synthetic'), 'case/view order')
    reject(lambda: cell(data, sites, truth, dict(raw, caps=np.array(CAPS)[::-1]), CAPS, 'synthetic'), 'wrong cap order')
    reject(lambda: qualify(dict(data, order=o[:, ::-1]), 3, 2, 'synthetic'), 'root/order disagree')
    reject(lambda: qualify(dict(data, truth=bad_y), 3, 2, 'synthetic'), 'stored truth mismatch')
    reject(lambda: qualify(dict(data, b=b[:, :1].repeat(2, 1)), 3, 2, 'synthetic'), 'not exactly a root edit')
    synthetic_package(data, raw, reject)
    print('Synthetic E18 cold check passed: both views, reordered geometry, 18 sealed actors, 576 outputs, eight failing fixtures.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--selection-sha')
    p.add_argument('--bootstrap', type=int, default=2000)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        req(HEX.fullmatch(a.selection_sha) and 0 <= a.bootstrap <= 20_000, 'invalid release digest/bootstrap count')
        proof = grade(a.root, a.selection_sha, a.bootstrap)
        dest = a.root / 'artifacts/E18'
        out = dest / 'cold-held-proof.json'
        write_new(out, json.dumps(proof, sort_keys=True, indent=2, allow_nan=False) + '\n')
        write_new(dest / 'cold-held-curves.csv', render_csv(proof['sizes']))
        print(f'{out}: {proof["independently_graded_witnesses"]} physical bit outputs, sha256 {seal(out)}')
