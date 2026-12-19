"""Publish the locked pinned-path results with exact denominators and conditional inference costs."""
from statistics import median
import numpy as np
from regrade import OUT,ROOT,CRAM,HERE,SEEDS,SHORT,read,sha

NAMES={'strm':'STRM','attention':'EBR attention','pairs':'EBR latent pairs','cram':'CRAM'}

def pct(v,n):
    return f'{100*v/n:.2f}%'


def summary(folder):
    d=report[folder]
    n=d['formulas_per_depth']
    rows=d['rows']
    def row(name,cap):
        r=rows[f'{name}-{cap}']
        count=np.sum([v['cells'] for v in r],axis=0)
        t=median(v['seconds'] for v in r)
        return '| '+ ' | '.join([NAMES[name],str(cap),*[pct(c,n*3) for c in count],
                                  pct(sum(count),9*n),f'{t:.3f} s'])+' |'
    lines=['| One return | Cap | Depth 1 | Depth 3 | Depth 6 | Overall | Decode |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k,v in SHORT.items():
        lines.append(row(k,v))
    for k,v in SHORT.items():
        opt=768 if k=='cram' else lock[k]['selected']
        if opt!=v:
            lines.append(row(k,opt))
    return '\n'.join(lines)


def detail(folder):
    lines=['| Model | Cap | D1 | D3 | D6 | Failures after all roots correct / all roots correct |',
           '|---|---:|---:|---:|---:|---:|']
    for tag,rows in report[folder]['rows'].items():
        name,cap=tag.split('-')
        cells=['/'.join(str(v['cells'][i]) for v in rows) for i in range(3)]
        f=sum(v['continuation_errors'] for v in rows)
        c=sum(v['all_roots'] for v in rows)
        lines.append('| '+' | '.join([NAMES[name],cap,*cells,f'{f:,} / {c:,}'])+' |')
    return '\n'.join(lines)


def ci():
    lines=['| Difference in points | All | D1 | D3 | D6 |','|---|---:|---:|---:|---:|']
    def fmt(v):
        return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
    for k,v in report['comparison']['paired_pp'].items():
        for name,label in NAMES.items():
            k=k.replace(name+'-',label+' ')
        lines.append('| '+' | '.join([k,fmt(v['pooled']),*map(fmt,v['depth'])])+' |')
    return '\n'.join(lines)


def work():
    lines=['| Fit | Parameters | Updates | Sampled boards per fit | Median fit |',
           '|---|---:|---:|---:|---:|']
    for name in ('strm','attention','pairs'):
        cards=[lock[f'{name}-{s}'] for s in SEEDS]
        p=cards[0]
        assert all(q['parameters']==p['parameters'] and q['steps']==p['steps'] for q in cards)
        seconds=median(q['train_s'] for q in cards)
        lines.append(f"| {NAMES[name]} | {p['parameters']:,} | {p['steps']:,} | {48*p['steps']:,} | {seconds:.1f} s |")
    f=read(CRAM/lock['cram']['fit_path'])
    lines.append(f"| CRAM | {len(f['weights'])} coefficients | {len(f['objective_curve'])-1} optimizer callbacks | {f['conditional_rows']:,} conditional examples | {1000*f['fit_s']:.1f} ms optimizer only |")
    return '\n'.join(lines)


def curves():
    lines=['| Model | 1 | 3 | 6 | 8 | 12 | 16 | 24 | 32 | Chosen |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in ('strm','attention','pairs'):
        lines.append('| '+' | '.join([NAMES[k],*[str(r['valid']) for r in lock[k]['curve']],str(lock[k]['selected'])])+' |')
    return '\n'.join(lines)


def screen():
    lines=['| Arm | Embedding multiplier | Latent at pins | Step | Peak LR | D1 | D3 | D6 | Overall |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in read(OUT/'contrast/results.json')['results']:
        mode,strength,step,lr,_=v['config']
        lines.append('| '+' | '.join([v['key'],f'{strength:g}','zero' if mode=='clamp' else 'retained',f'{step:.2f}',f'{lr:g}',*map(str,v['valid']),str(v['total'])])+' |')
    return '\n'.join(lines)


def write():
    m=report['comparison']['margin']
    mc=read(OUT/'mac/pilot.json')
    def cost(name):
        p=mc[name]
        return f"{p['cpu']['median_ms']:.1f} / {p['mps']['median_ms']:.1f}"
    body=f"""# Pinned 3-XOR after representation and training changes

[Original table](../../runs/V01-validity.md) · [Earlier compact ports](../E07/assessment/results.md) · [Design](plan.md) · [Selection lock](../../artifacts/E10/comparison/lock.json) · [Independent regrade](../../artifacts/E10/regrade.json)

## Fresh confirmation

Predict a single full assignment of 16 bits. Ten are fixed. Six ternary equations determine the six hidden bits uniquely. There are six independent deductions at depth 1, two paths of length 3, or one path of length 6. All three groups have the same number of unknowns and constraints. Every active equation and every pin must hold. The networks see memberships, observed bits and right-hand sides. They never receive path order or an intermediate solved bit.

{summary('comparison')}

Each depth contains 512 new formulas shared across seeds 11, 29 and 53. One answer per formula per seed. The two neural columns use distinct trained weights across seeds. EBR also varies its one Gaussian start. CRAM fits a single convex objective and varies its heat-bath stream. All use the same test IDs. Test generation used seed 1907138 after the lock. The 8-call neural rows and 192-proposal CRAM are the primary comparison. Additional rows give the development-selected neural cap when different and the longer CRAM policy. A proposal and a neural call have different costs. Decode is the median one-thread CPU wall over the entire panel, excluding loading and grading. CRAM includes table assembly. Other processes were running.

**Energy versus search.** The scorer enumerated all 64 possible completions per formula. It found exactly one satisfying completion every time. For the fitted discrete CRAM objective that completion was the strict minimum on {m['positive']:,}/{m['n']:,} formulas, with smallest invalid-minus-valid gap {m['minimum']:.4f} in learned units. Enumeration is only an audit. A short-chain error on such a formula is a search error. This check says nothing about the minima of EBR's continuous scalar. The 192-move and 768-move rows use temperatures {lock['cram']['selected_temp']:g} and 0.35 respectively. Their difference combines length and temperature. See [the same-temperature CRAM intervention](../E09/cram/results.md) on a separate panel.

### Fixed-seed uncertainty

{ci()}

Differences are absolute percentage points. The 95% percentile intervals use 5,000 resamples of entire formulas within depth, retaining the paired seeds. They condition on weights and random streams. A zero-width interval at saturation supplies no population guarantee.

## Requested replay on the old 160 formulas per depth

{summary('original')}

These are the exact original V01 IDs at k=3. They were already seen in the earlier report. The new training and development banks exclude them even after reordering equations. This is a retrospective check, separate from the fresh panel. Changes include training distribution, architecture, optimizer, budget and inference. The old compact benchmark trained on 4,800 formulas across 30 cells, including just 480 pinned k=3 examples. These fits use 7,680 pinned k=3 formulas and development uses a common 1,536. This specialization cannot be applied directly to unpinned random systems.

## Which mechanisms changed?

- **STRM** uses a 32-dimensional state, two attention heads, typed pin and right-hand-side embeddings, and a shared variable → equation → variable update. The mask routes messages along incidence edges. Each channel has a distinct relaxation rate. The output reads the slow half. Training unrolls eight updates, differentiates the last four and adds a 0.25 correctness loss to the free-bit loss. Peak LR 0.0014.
- **EBR attention** uses the same type of routed block inside a learned scalar. It retains normalized latent-gradient steps, two training candidates, a 0.25 microstep loss and 0.02 noise during training. Six steps are unrolled, the final three differentiated. The selected port multiplies the observed embeddings by four, suppresses latent contributions on known variables inside the scalar, uses nominal step 64 and peak LR 0.003. The return is an endpoint from one start. Energy ranking and checker reranking are absent.
- **EBR latent pairs** replaces attention with [learned unary and diagonal bilinear terms](pairs/plan.md) on the hidden states. It conditions on observed zero and one counts and the raw right-hand side. It uses the same gradient-based EBR update. This is a stronger structural prior than membership alone.
- **CRAM** uses observed counts and the right-hand side to select unary and pair coefficients on binary spins. With ten pins, every row touches only one or two unknowns. Thus pair terms can represent each remaining interaction. The coefficients are learned by regularized conditional pseudolikelihood. The convex optimizer, local parameter tying and binary domain are adaptations of the graph-coloring method.

{work()}

The optimizer-only CRAM time omits feature extraction, compression, calibration and assembly. Neural times are accumulated training-loop wall for the selected fits, excluding validation. These are different training workloads. See [controls](../E09/graph-locked-design.md), [E10 screen](plan.md), [attention driver](run.py), [latent pair driver](pairs/run_context.py) and [CRAM controls](../E09/cram/results.md).

### Development interventions on the attention energy

{screen()}

Counts out of 512 per depth and 1,536 pooled. Same initialization, training-index stream, seed 11, first 800 updates, cap 8 and development cases. These are exploratory controls, including follow-ups after the screen. The x4 change applies to the pin-status and right-hand-side embeddings during training and inference. It helps alone, yet the joint effect depends on step and masking. At x4 with pinned latents suppressed, changing step 22.44 to 64 at LR 0.0014 increases the pooled count from 366 to 1,288. Raising LR alone reduces it to 60. The results implicate input scale and optimization together. They do not measure an intrinsic propagation limit.

The initial screen also included six learned sum or linear pooling variants, all at 14–28/1,536 after 800 updates. The separate latent-pair study screened eight settings. Each screen advanced three candidates to 3,200 and used the predeclared improvement rule for extensions. The 800-update failures were screened out early. They may respond to longer training.

### Development choice of call count

{curves()}

Counts on the 1,536 development formulas at seed 11, one endpoint. The tie breakers are equation count and then lower cap. Frozen before the test. The fixed eight-call rows remain visible even if the development-selected cap loses.

### Raw counts in seed order 11 / 29 / 53

On fresh test formulas (512 per depth)

{detail('comparison')}

On archived formulas (160 per depth)

{detail('original')}

A root is the unknown in the first equation of a path. The continuation column conditions on all roots being correct in the returned assignment. An error elsewhere does not establish a causal failure to propagate.

## Local device check

At batch 48, CPU / MPS median milliseconds per optimizer update were {cost('strm')} for STRM and {cost('ebr')} for attention EBR. Timed independently per backend after four warm-ups and over 15 synchronized updates, with concurrent work on the Mac. The hybrid MPS path uses explicit CPU stablemax and contiguous upstream gradients. With identical draws the largest aggregate relative gradient discrepancy across three paired batches per method was {max(max(mc[k]['relative_gradient_errors']) for k in ('strm','ebr')):.2g}. These kernel checks cover this batch and geometry. They do not guarantee identical training trajectories or timings on larger models. [Probe](mac/probe.py) · [raw measurements](../../artifacts/E10/mac/pilot.json)

[Archived XOR solvability audit](original_audit.py) · [raw outputs and costs](../../artifacts/E10/comparison/scores.json) · [archived transfer](../../artifacts/E10/original/scores.json) · [verification code](regrade.py)
"""
    (HERE/'results.md').write_text(body)


if __name__=='__main__':
    report=read(OUT/'regrade.json')
    assert report['lock']==sha(OUT/'comparison/lock.json')
    lock=read(OUT/'comparison/lock.json')
    write()
