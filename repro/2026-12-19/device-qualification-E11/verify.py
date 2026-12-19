#!/usr/bin/env python3
"""Check archived device evidence and role labels without device execution."""
import hashlib
import json
from pathlib import Path, PurePosixPath

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H / 'evidence'
def verify(condition,why):
    if not condition: raise ValueError(why)
def load(p):
    return json.loads(p.read_bytes())
def main():
    m=load(H/'MANIFEST.json')
    verify(m['public_architecture_commit']=='563b42c5b1d4eef7cc82c81f3da2c56347b115b4'
           and len(m['exact_files'])==11,'wrong historical source')
    for n,r in m['exact_files'].items():
        q=PurePosixPath(n)
        verify(not q.is_absolute() and '..' not in q.parts,'unsafe receipt path')
        p=R/n
        verify(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(H)
               and p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],
               f'changed {n}')
    torch=load(E/'mac-native-mps.json')
    verify(torch['stack']['fallback'] is False and torch['float64']['accepted'] is False,'not the original MPS control')
    speed={}
    for k,r in torch['models'].items():
        a=r['actual_inference']
        verify(a['qualified'] and a['B']==8 and a['K']==12 and a['decisions']['stable_free']==0 and
               r['native_loss_training']['one_real_update'] is False,'inference change or unexpected optimizer result')
        speed[k]=[a['cpu']['steady_median_ms'],a['mps']['steady_median_ms']]
    j,c=map(lambda n:load(E/n),('mac-jax-apple-metal-fp32.json','mac-jax-apple-cpu-v2.json'))
    verify(j['device']=='METAL:0' and c['device_kind']=='cpu' and j['reference_sha']==c['reference_sha']
           and not j['native_ebr_fp64_loss_exercised'] and not c['native_ebr_fp64_loss_exercised'],
           'compared a different context or claimed the omitted loss')
    verify(set(j['forced_additional'])=={'0','1','7','15','31'} and set(c['forced_additional'])==set(j['forced_additional']),
           'forced-state audit is incomplete')
    for r,n in ((j,23),(c,19)):
        q=r['compiled_fixed_K8']
        verify(not r['qualified_subset'] and not q['logits']['qualified'] and q['changed_argmax']==0 and
               q['logits']['outside']==n and q['logits']['n']==1296,'must retain raw-replay failure and unchanged decisions')
    t=load(E/'cuda-r12-r24-forensics-v3.json')
    verify(t['status']=='REJECT_ORIGINAL_TOLERANCES' and t['backend_pair'][1]['name']=='Tesla T4'
           and t['cells']['random12-attention']['first_free_bit_change_K']==16
           and t['cells']['random12-strm']['first_raw_tolerance_failure_K']==32,
           'different device, retained numerical threshold or raw replay reason')
    print(json.dumps({'exact_receipts_and_sources':11,'strict_torch_B8_K12_cpu_mps_ms':speed,
       'native_MPS_optimizer_updates':0,'historical_jax_metal_real_device':j['device'],
       'compiled_K8_metal_cpu_ms':[q['compiled_fixed_K8']['timing']['steady_median_ms'] for q in (j,c)],
       'full_bit_exact_or_full_training_claim':False,'separate_T4_wider_raw_replay':t['status']},sort_keys=True))
if __name__=='__main__':main()
