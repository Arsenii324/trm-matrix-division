#!/usr/bin/env python3
"""Check that the legacy source and result packets still match their receipts."""
import hashlib
import json
from pathlib import Path, PurePosixPath

P = Path(__file__).resolve().parent
R = P.parents[2]
E = P / 'evidence'
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def get(f):
    return json.loads(f.read_bytes())
def check(ok, why):
    if not ok:
        raise ValueError(why)
def main():
    spec=get(P/'MANIFEST.json')
    expect=spec['exact_release_files']
    check(len(expect)==20,'wrong source release roster')
    for n,v in expect.items():
        p=PurePosixPath(n)
        check(not p.is_absolute() and '..' not in p.parts, 'unsafe data path')
        f=R/n
        check(not f.is_symlink() and f.resolve().is_relative_to(R) and
              f.stat().st_size==v['bytes'] and sha(f)==v['sha256'],f'changed source or measurement: {n}')
    p=E/'e10'
    choice=get(p/'selection.json')
    stages=get(p/'complete.json')
    menu=get(p/'finalists.json')
    check(menu['run_sha']==choice['driver']==sha(R/'experiments/E10/run.py') and
          choice['source']==sha(R/'experiments/E10/arms.py')==spec['e10_base_model_sha256'] and
          choice['arm'] in menu['arms'] and stages['11']==choice['dev'], 'not the original E10 development choice')
    for seed,digest in stages.items():
        check(sha(p/f"seed-{seed}-dev-{choice['steps']}.json")==digest,'old fit-development score receipt differs')
    control=get(p/'fixed-800-step-controls.json')
    check(len(control['results'])==8, 'contrast roster changed')
    q=E/'finite-objective'
    terminal=get(q/'complete.json')
    plan=get(q/'plan.json')
    base=R/'experiments/REC1'
    check(terminal['plan']==sha(q/'plan.json') and
          plan['code']==sha(base/'conditional_objective_causal_path.py') and
          plan['protocol']==sha(base/'conditional-objective-causal-path.md'), 'finite source lock changed')
    for k,d in terminal['result'].items():
        f=q/(k.replace('/','-')+'.json')
        x=get(f)
        check(sha(f)==d and x['plan']==terminal['plan'] and set(x['data'])=={'2561','2562'},
              f'actual comparison link changed: {k}')
    print(json.dumps({'exact_file_receipts':len(expect),'pinned_path_E10_dev_seed_receipts':len(stages),
                      'E10_800_update_control_cells':len(control['results']),
                      'finite_state_objective_actor_pairs':len(terminal['result'])},sort_keys=True))
if __name__=='__main__':main()
