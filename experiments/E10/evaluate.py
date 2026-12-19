"""Fresh evaluation on anchored paths. The locked E09 joint evaluation is independent."""
from pathlib import Path
import random
import sys
import time
import json
import arms
from arms import fit,net,torch,np,read,sha,put,ROOT,OUT,HERE
from fit import raw,graph_tensors,inference,raw_witness,CRAM,SEEDS,npz
import core
from bank import key,generate,geometry

build_attention=arms.make
attention_options=arms.ARMS.copy()
sys.path.insert(0,str(HERE/'pairs'))
import context
arms.ARMS.update(attention_options)
torch.set_num_threads(1)
DEST=OUT/'comparison'
DEPTHS=(1,3,6)
CAPS=(1,3,6,8,12,16,24,32)
SOURCES=[Path(__file__),Path(net.__file__),Path(fit.__file__),Path(arms.__file__),Path(context.__file__),Path(core.__file__)]
ARMS=('strm','attention','pairs')


def grades(d,bits):
    assert bits.shape==(1536,1,16) and np.isin(bits,[0,1]).all()
    good,count=raw_witness(d,bits)
    assert ((d['known']<0)|(d['known']==bits[:,0])).all()
    full=d['A'][:,:6].astype(np.int32)@bits.transpose(0,2,1)
    check=(full[:,:,0]%2==d['b'][:,:6])
    assert np.array_equal(check.sum(1),count[:,0]) and np.array_equal(check.all(1),good[:,0])
    dep=d['pos'].max(1)
    return dict(valid=int(good.sum()),rows=int(count.sum()),cells=[int(good[dep==j].sum()) for j in DEPTHS])


def load(name,s):
    if name=='strm':
        f=fit.OUT/f'strm-masked-s{s}'
        cp=f/'12800.pt'
        m=net.build('strm',True,0)
        alpha=0
        steps=12800
    else:
        pre=OUT if name=='attention' else OUT/'pairs'
        choice=read(pre/'selection.json')
        assert choice['source']==sha(SOURCES[3 if name=='attention' else 4])
        done=read(pre/'complete.json')
        tag=choice['arm']
        steps=choice['steps']
        f=pre/tag/f'ebr-masked-s{s}'
        assert done[str(s)]==sha(f/f'dev-{steps}.json')
        cp=f/f'{steps}.pt'
        m=(build_attention if name=='attention' else context.make)(tag)
        alpha=arms.ARMS[tag][2]
        assert m.head.model.inner.level.config.step_size==alpha
    r=read(f/f'dev-{steps}.json')
    assert sha(cp)==r['checkpoint_sha'] and sha(f/f'dev-{steps}.npz')==r['prediction_sha']
    state=torch.load(cp,map_location='cpu',weights_only=True)
    spec=state['provenance']
    assert state['step']==steps and spec['seed']==s and spec['route']=='masked'
    assert spec['train_sha']==sha(fit.E07/'train.npz') and spec['dev_sha']==sha(CRAM/'dev.npz')
    m.load_state_dict(state['state'],strict=True)
    return m,alpha,f/f'dev-{steps}.npz',dict(steps=steps,train_s=r['fit_s'],weights=sha(cp),
              parameters=sum(p.numel() for p in m.parameters()),source=str(cp.relative_to(ROOT)))


def choose():
    assert not (DEST/'test.npz').exists()
    d=raw(CRAM/'dev.npz')
    inputs=graph_tensors(d,'dev')
    config={}
    for name in ARMS:
        curves=[]
        for s in SEEDS:
            m,alpha,dev,meta=load(name,s)
            config[f'{name}-{s}']=meta
            starts=None
            for cap in (CAPS if s==11 else (8,)):
                x=inference(m,'strm' if name=='strm' else 'ebr',inputs,s,cap,alpha,1)
                if starts is None:
                    starts=x['start_sha256']
                assert starts==x['start_sha256']
                if cap==8:
                    with np.load(dev) as a:
                        assert np.array_equal(d['ids'],a['ids']) and np.array_equal(a['bits'],x['bits'])
                if s==11:
                    curves.append(dict(cap=cap,seconds=x['seconds'],**grades(d,x['bits'])))
        config[name]=dict(curve=curves,selected=max(curves,key=lambda v:(v['valid'],v['rows'],-v['cap']))['cap'])
    cr=read(CRAM/'lock.json')['choices']['pins']
    assert cr['fit_sha']==sha(CRAM/cr['fit_path'])
    config['cram']=cr
    config['sha']={str(f.relative_to(ROOT)):sha(f) for f in SOURCES}
    with (DEST/'lock.json').open('x') as out:
        json.dump(config,out,indent=2,allow_nan=False)
    return config


def bank():
    paths=core.old_paths()+[CRAM/'dev.npz',CRAM/'held.npz']
    before=set()
    for path in paths:
        with np.load(path) as a:
            before.update(key(x,y,z) for x,y,z in zip(a['A'],a['b'],a['known']))
    seed=1907138
    rng=random.Random(seed)
    ids=[]
    data=[]
    for dep in DEPTHS:
        for i in range(512):
            while True:
                A,b,h,_=generate(rng,dep)
                uid=key(A,b,h)
                if uid not in before: break
            before.add(uid)
            ids.append(uid)
            data.append((A,b,h))
    A,b,h=map(np.stack,zip(*data))
    d=dict(A=A,b=b,known=h,pos=geometry(A,b,h),ids=np.array(ids))
    assert np.array_equal(d['pos'].max(1),np.repeat(DEPTHS,512))
    target=DEST/'test.npz'
    if target.exists():
        previous=raw(target)
        assert all(np.array_equal(d[k],previous[k]) for k in d)
    else:
        npz(target,**d)
    put(DEST/'bank.json',dict(seed=seed,ids=len(ids),sha=sha(target),locked=sha(DEST/'lock.json')))
    other=fit.OUT/'joint/test.npz'
    if other.exists():
        with np.load(other) as f:
            assert not set(f['ids']).intersection(ids)
    return d


def score():
    DEST.mkdir(exist_ok=True)
    f=DEST/'lock.json'
    c=read(f) if f.exists() else choose()
    assert c['sha']=={str(p.relative_to(ROOT)):sha(p) for p in SOURCES}
    d=bank()
    inp=graph_tensors(d,'test')
    rows=[]
    def record(name,s,cap,y,dt):
        result=dict(name=name,seed=s,cap=cap,seconds=dt,**grades(d,y))
        path=DEST/f'{name}-s{s}-c{cap}.npz'
        if path.exists():
            with np.load(path) as a:
                assert np.array_equal(a['ids'],d['ids']) and np.array_equal(a['bits'],y)
        else:
            npz(path,ids=d['ids'],bits=y)
        result['sha']=sha(path)
        print(result,flush=True)
        rows.append(result)
    for s in SEEDS:
        for name in ARMS:
            m,a,_,meta=load(name,s)
            assert meta==c[f'{name}-{s}']
            for cap in sorted({8,c[name]['selected']}):
                p=inference(m,'strm' if name=='strm' else 'ebr',inp,s,cap,a,1)
                record(name,s,cap,p['bits'],p['seconds'])
        cr=c['cram']
        assert cr['fit_sha']==sha(CRAM/cr['fit_path'])
        w=read(CRAM/cr['fit_path'])['weights']
        for cap,t in ((192,cr['selected_temp']),(768,.35)):
            start=time.monotonic()
            model=core.NativeDecoder(core.native_pairs(d,'pins',w))
            y,_=core.predict(model,core.as_inputs(d,'test'),cap,t,s,cr['calibration'])
            record('cram',s,cap,y,time.monotonic()-start)
    out=DEST/'scores.json'
    if not out.exists():
        put(out,rows)
    else:
        assert [r['sha'] for r in rows]==[r['sha'] for r in read(out)]


if __name__=='__main__':
    score()
