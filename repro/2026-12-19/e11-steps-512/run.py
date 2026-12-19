#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('e11-steps')/'evidence'
sys.path.insert(0,str(OLD))
import run as op
from verify import banks, output_grade, require
def main():
    p=argparse.ArgumentParser(description='Frozen original E11 chain operators; exact K512 continuous rerun')
    p.add_argument('model',choices=('strm','pairs','attention'))
    p.add_argument('H',type=int,choices=(12,24))
    p.add_argument('seed',type=int,choices=(11,29,53))
    p.add_argument('output',type=Path)
    a=p.parse_args()
    require(not a.output.exists(),'refusing to overwrite an existing trace')
    torch.set_num_threads(1)
    source=banks(a.H)
    model=op.actor(a.model,a.seed)
    wide,native=op.original_loop()
    slabs=[]
    with patch.object(op.NET,'unpack',wide['unpack']),patch.object(op.NET.RawRows,'bind',wide['bind']):
        for j in (0,1):
            o=wide['graph'](source['A'],source['b'][:,j],source['known'])
            native['CAP']=tuple(range(1,129))
            start,c0=native['shape_track'](model,a.model,o,a.seed,op.ARM[a.model],32,128)
            native['CAP']=tuple(range(1,513))
            full,c1=native['shape_track'](model,a.model,o,a.seed,op.ARM[a.model],32,512)
            require(np.array_equal(start,full[:,:128]) and np.isfinite(full).all(),'same-backend prefix differs or nonfinite')
            require(c0['actual_module_calls']==256 and c1['actual_module_calls']==1024 and c0['native_starts']==c1['native_starts'],'bad physical clock')
            if slabs:
                require(c1['native_starts']==starts,'cross-view EBR starts changed')
            starts=c1['native_starts']
            slabs.append(full)
    data=np.stack(slabs,axis=1)>0
    whole,profile,_=output_grade(source,a.H,data)
    with a.output.open('xb') as f:
        np.savez_compressed(f,signs=np.packbits(data,axis=-1,bitorder='little'),physical_K=np.arange(1,513),
                            whole=whole.sum(0),far=profile[:,:,-1].sum(0))
    print('K128/K512 complete and far:',[(int(whole[:,i].sum()),int(profile[:,i,-1].sum())) for i in (127,511)])
if __name__=='__main__':main()
