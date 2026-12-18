"""Frozen examples, train-only supervision and independent raw-equation grading."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SAT = ROOT / 'experiments/S05/n16-frozen.npz'
XOR = ROOT / 'experiments/colab-sapfir05-xor-20261218/frozen'
HASHES = {
    SAT: 'd9b47995a416072b0c0477cfec175dbf118a888ed694831d19846968d17e5dff',
    XOR/'train.npz': '9e5ab7b000af5f6d9e5061ce87a8193a5fbf5977a6ca8fab7801348524d1697f',
    XOR/'dev.npz': '9d8ae5573f5355bfad615a0d65e7ecf7faa0d81a1f18a2adea4a086fae665a54',
    XOR/'test.npz': '091fbb72291990e0f24f0c3f80aa973eef172eea8e25eb248ed10caa66070cfc',
}
CELLS = tuple(f'{tag}-k{k}' for tag in ('fan1','fan3','fan6','rnd8','rnd14','rnd20')
              for k in (2,3,4,5,7))


@dataclass(frozen=True)
class Inputs:
    """Only these fields cross the inference boundary. Indices address the fixed split."""
    task: str
    split: str
    features: torch.Tensor       # [rows, variable, feature]
    pins: torch.Tensor           # -1 means free
    offset: int = 0              # S05 seeds the decoder with the global ordinal

    def batch(self, indices):
        ix = torch.as_tensor(indices, dtype=torch.long)
        if ix.ndim != 1 or not len(ix) or ix.min() < 0 or ix.max() >= len(self.pins):
            raise IndexError('invalid row selection')
        return Batch(self, ix)


@dataclass(frozen=True)
class Batch:
    inputs: Inputs
    ix: torch.Tensor

    @property
    def pins(self):
        return self.inputs.pins[self.ix]

    def pair_features(self):
        x = self.inputs.features[self.ix]
        if self.inputs.task == 'xor':
            # The compact CRAM adapter used signed incidence only after the count features.
            x = torch.cat((x[..., :20], x[..., 40:]), -1)
        return x.flatten(1).float()


@dataclass(frozen=True)
class Targets:
    rows: torch.Tensor
    y: torch.Tensor
    pool: np.ndarray | None = None


@dataclass(frozen=True)
class Panel:
    inputs: Inputs
    ids: np.ndarray
    cells: np.ndarray
    eligible: np.ndarray
    terms: np.ndarray
    rhs: np.ndarray | None
    train: Targets | None

    def grade(self, bits):
        """Return full witness and number of satisfied constraints. Never match a label."""
        bits = np.asarray(bits)
        if bits.shape != (len(self.ids), 16) or not np.isin(bits, [0, 1]).all():
            raise ValueError('expected one binary 16-vector per formula')
        if self.rhs is None:
            c = self.terms
            v = bits[np.arange(len(bits))[:, None, None], np.maximum(abs(c) - 1, 0)]
            matches = ((c != 0) & (v == (c > 0))).any(-1)
            active = (c != 0).any(-1)
        else:
            active = self.rhs >= 0
            matches = (np.sum(self.terms * bits[:, None, :], -1) % 2 == self.rhs) & active
        pins = self.inputs.pins.numpy()
        ok = (matches | ~active).all(1) & ((pins < 0) | (bits == pins)).all(1)
        if (ok & ~self.eligible).any():
            raise ValueError('contradiction with eligibility certificate')
        return ok, matches.sum(1)


def _signed(c):
    x = np.zeros((len(c), 16, 80), dtype=np.int8)
    i, j, k = c.nonzero()
    v = c[i, j, k]
    x[i, abs(v)-1, j] = np.sign(v)
    return torch.from_numpy(x)


def _counts(a, b, pins):
    """Compact study features. Includes the original known-ones count shortcut."""
    a = torch.from_numpy(a).float()
    b = torch.from_numpy(b).float().clamp(0, 1)
    ones = (a @ (pins == 1).float().unsqueeze(2)).squeeze(2).long()
    free = (a @ (pins < 0).float().unsqueeze(2)) / 7
    cat = F.one_hot(ones, 8).float()
    factors = torch.cat((cat*(1-b[..., None]), cat*b[..., None], free), -1)
    incidence = a.transpose(1, 2)
    return torch.cat((F.one_hot(pins+1, 3).float(), (incidence @ factors).clamp(max=3),
                      incidence, incidence*(2*b-1)[:, None, :]), -1)


def load(task, split):
    if task not in ('sat', 'xor') or split not in ('train', 'dev', 'test'):
        raise ValueError((task, split))
    path = SAT if task == 'sat' else XOR/f'{split}.npz'
    if sha256(path.read_bytes()).hexdigest() != HASHES[path]:
        raise ValueError(f'wrong frozen release: {path}')
    with np.load(path, allow_pickle=False) as d:
        supervision = None
        if task == 'sat':
            prefix = 'valid' if split == 'dev' else split
            terms, m, number, sat = (d[f'{prefix}_{key}'] for key in ('clauses','size','id','sat'))
            rhs = None
            eligible = sat.astype(bool)
            ids = np.array([f'{split}/{size}/{i}' for size, i in zip(m, number)])
            cells = np.array([f'rand16-{size}' for size in m])
            pins = torch.full((len(m), 16), -1)
            inputs = Inputs(task, split, _signed(terms), pins, dict(train=0, dev=3840, test=4800)[split])
            if split == 'train':
                supervision = Targets(torch.from_numpy(np.flatnonzero(eligible)),
                                      torch.from_numpy(d['train_y']).long(), d['train_pool'])
        else:
            terms, rhs, ids = d['A'], d['b'], d['ids']
            pins = torch.from_numpy(d['known']).long()
            cells = np.array(CELLS)[d['cell']]
            eligible = np.ones(len(ids), bool)
            inputs = Inputs(task, split, _counts(terms, rhs, pins), pins)
            if split == 'train':
                supervision = Targets(torch.arange(len(ids)), torch.from_numpy(d['y']).long())
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate split identity')
    return Panel(inputs, ids, cells, eligible, terms, rhs, supervision)
