"""Reproduce the two public graph-coloring runs from pinned EBR code and GRAM data."""
from pathlib import Path
import argparse, hashlib, tarfile, sys, importlib
from urllib.request import urlopen
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = '5036bda850a3db12f0db381935d1a4cbbfda9c30'
SRC = HERE / ('ebr-' + REV)
DATA = HERE / 'data'
WEIGHTS = 'https://huggingface.co/wxingxu/ebr/resolve/da0172a51409281079094bb5f6d19b5bdc1c44bb/graph-coloring/'
CHECKS = {
    'upstream.tar.gz': '330cc5f7d18adf8b4e4a182991c694cdf5f760ef6d18196b07a3cf07dab68beb',
    'gc8.pth': '0014171682b385586aa8c47e9ccf16d3eabba1c12d76b54b4875fadc0bfa0ece',
    'gc10.pth': '700ecf9f8ba974050e01716642c746a21b3c62f5c1790f9520d99f7a87de7d6f',
    'gc8_train.npy':'470e8e00b59f471ae8596241811d05c5064c83669b432e38805b4416ecfe1a16',
    'gc8_y.npy':'3e20eea2e97d44bd71457cc7b20321d45c5aa26946887616d12079f906429748',
    'gc8_test.npy':'e04461d25ee508bd228b335114a2a507c3e77dfc354273c54fd2d83706736681',
    'test_y8.npy':'8dd3cfe6a90bf27bd2a7bd64abeb7129cec23ed1922d6f1f254a3d4dec9d618a',
    'gc10_train.npy':'dd3e63ada1de8c342b13289ac7ba56b97b4f7c20a6e4f72cdadc102458411f62',
    'gc10_y.npy':'7444a8e937fcc854eb306779bdc69326b4938f728d70491d8e1fa9fcf4566a03',
    'gc10_test.npy':'97815d8cf86ef714b0a8aae8c4e055e3cbd80cc1dce7096d25dce143da441b9c',
    'test_y10.npy':'9cd7626b32f9aa0f41896530136918aa695a8942c69c66b2cf33de3f7c9c283d',
}

def checked(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKS[path.name]:
        raise ValueError(f'Checksum failed for {path}')
    return path

if not SRC.is_dir():
    with tarfile.open(checked(HERE/'upstream.tar.gz')) as t:
        t.extractall(path=HERE, filter='data')
    importlib.invalidate_caches()
sys.path.insert(0, str(SRC))

def prepare(n, raw):
    from dataset.build_graph_coloring_dataset import convert
    files = {'train_adjacencies':raw/f'gc{n}_train.npy','train_colorings':raw/f'gc{n}_y.npy',
             'test_adjacencies':raw/f'gc{n}_test.npy','test_colorings':HERE/f'test_y{n}.npy'}
    convert({k:np.load(checked(p), allow_pickle=False) for k,p in files.items()}, n, str(DATA/f'graph-coloring-{n}'))

def evaluate(n, cache, out, batch, samples):
    from evaluators import gram
    from utils import checkpoint
    # Public releases contain just tensors and plain metadata. Keep unpickling restricted.
    checkpoint.torch_load = lambda path, map_location: torch.load(path, weights_only=True,map_location=map_location)
    path = cache/f'gc{n}.pth'
    if not path.exists():
        cache.mkdir(exist_ok=True,parents=True)
        with urlopen(WEIGHTS + path.name, timeout=180) as src:
            buf = src.read(60000000)
        if hashlib.sha256(buf).hexdigest()!=CHECKS[path.name]:
            raise ValueError('Bad checkpoint download')
        path.write_bytes(buf)
    print(f'GC{n} on CPU, batch {batch}, samples {samples}, PyTorch {torch.__version__}',flush=True)
    res=gram.run(str(checked(path)),str(DATA/f'graph-coloring-{n}'),str(out/f'gc{n}'),
                 task='gc',batch=batch,samples=samples,device='cpu')
    print(res)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','eval'])
    p.add_argument('--nodes',nargs='+',type=int,choices=[8,10],default=[8,10])
    p.add_argument('--cache',type=Path,default=HERE/'weights')
    p.add_argument('--raw',type=Path,default=HERE.parent/'coloring_disjoint/data')
    p.add_argument('--out',type=Path,default=HERE/'published')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--samples',type=int,default=20)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    for n in a.nodes:
        if a.action=='prepare':
            prepare(n,a.raw)
        else:
            evaluate(n,a.cache,a.out,a.batch,a.samples)
