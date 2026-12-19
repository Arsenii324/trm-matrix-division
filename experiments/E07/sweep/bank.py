"""Generate just three fixed-depth, six-unknown training and evaluation strata."""
from pathlib import Path
import hashlib
import json
import random
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
OUT = ROOT/'artifacts/E07'
ORIGINAL = ROOT/'experiments/colab-sapfir05-xor-20261218/frozen'
DEPTHS = (1,3,6)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(A,b,h):
    return hashlib.sha256(bytes(h)+b''.join(sorted(bytes(r)+bytes([int(v)]) for r,v in zip(A,b) if v>=0))).hexdigest()


def generate(r,depth):
    order = r.sample(range(16),16)
    anchors, unknowns = order[:10], order[10:]
    y = np.array([r.randrange(2) for _ in order],np.uint8)
    h = np.full(16,-1,np.int8)
    h[anchors] = y[anchors]
    a = np.zeros((20,16),np.uint8)
    for i, t in enumerate(unknowns):
        free = [t] if i%depth == 0 else [t,unknowns[i-1]]
        a[i,free+r.sample(anchors,3-len(free))] = 1
    a[:6] = a[r.sample(range(6),6)]
    b = np.full(20,-1,np.int8)
    b[:6] = (a[:6] @ y) % 2
    return a,b,h,y


def geometry(a,b,h):
    assert (a[:,:6].sum(2)==3).all() and (a[:,6:]==0).all()
    assert np.isin(b[:,:6], [0,1]).all() and (b[:,6:]==-1).all()
    free = h < 0
    assert (free.sum(1)==6).all()
    pos = np.zeros(h.shape,np.int8)
    for i in range(1,7):
        roots = (a*free[:,None]).sum(2)==1
        new = free & (a*roots[:,:,None]).any(1)
        pos[new] = i
        free &= ~new
    assert not free.any()
    d = pos.max(1)
    for depth in DEPTHS:
        assert all(((pos[d==depth]==j).sum(1)==6//depth).all() for j in range(1,depth+1))
    return pos


def main():
    seen, old = set(), []
    for split in ('train','dev','test'):
        with np.load(ORIGINAL/f'{split}.npz') as raw:
            # Exclude old formula contents. Only train supplies targets.
            for i,(a,b,h) in enumerate(zip(raw['A'],raw['b'],raw['known'])):
                item = key(a,b,h)
                assert item not in seen
                seen.add(item)
                if split=='train' and (h>=0).sum()==10 and (a[:6].sum(1)==3).all():
                    old.append((a,b,h,i))
            if split=='train':
                y = raw['y']
                old = [(a,b,h,y[i]) for a,b,h,i in old]
    assert len(old)==480
    info = {}
    for split,n,seed in [('train',2400,1907131),('dev',160,1907132),('test',512,1907133)]:
        rng = random.Random(seed)
        records = old.copy() if split=='train' else []
        ids = [key(*s[:3]) for s in records]
        for depth in DEPTHS:
            while len(records)<len(old)*(split=='train')+n*(DEPTHS.index(depth)+1):
                row = generate(rng,depth)
                item = key(*row[:3])
                if item in seen:
                    continue
                seen.add(item)
                records.append(row)
                ids.append(item)
        a,b,h,y = map(np.stack,zip(*records))
        assert np.all(((a*y[:,None]).sum(2)%2==b)|(b<0)) and ((h<0)|(h==y)).all()
        pos=geometry(a,b,h)
        assert np.array_equal(np.unique(pos.max(1),return_counts=True)[1],np.repeat(len(a)//3,3))
        data = dict(A=a,b=b,known=h,pos=pos,ids=np.array(ids))
        if split=='train':
            data['y']=y
        path = OUT/f'{split}.npz'
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        info[split]=dict(n=len(a),seed=seed,sha=sha(path),original=len(old) if split=='train' else 0)
    info['source']=sha(Path(__file__))
    (OUT/'bank.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':
    main()
