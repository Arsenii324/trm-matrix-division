"""SAPFIR adapters for SAT, XOR, and the two fixed GRAM coloring panels."""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import vendor as v
from .tasks import Batch

RECIPES = {
    'sat': dict(strm=('base','source'), ebr=('base','source1','source'),
                cram=('base','source','source_lr1')),
    'xor': dict(strm=('compact',), ebr=('compact',), cram=('compact',)),
    'gc8': dict(strm=('compact',), ebr=('compact',), trm=('compact',)),
    'gc10': dict(strm=('compact',), ebr=('compact',), trm=('compact',)),
}


@dataclass(frozen=True)
class Recipe:
    task: str
    model: str
    variant: str
    train_segments: int | None = None

    def __post_init__(self):
        if self.variant not in RECIPES.get(self.task, {}).get(self.model, ()):
            raise ValueError(f'unknown recipe {self}')
        if self.train_segments is not None and (
            self.task not in ('gc8', 'gc10') or self.model != 'ebr' or
            type(self.train_segments) is not int or self.train_segments < 1
        ):
            raise ValueError('train_segments is a positive integer for compact coloring EBR only')

    @property
    def multiset(self):
        return self.model == 'ebr' and self.variant == 'source'

    @property
    def full_batch(self):
        return self.model == 'cram' and self.variant.startswith('source')

    @property
    def sites(self):
        return {'gc8': 8, 'gc10': 10}.get(self.task, 16)

    @property
    def classes(self):
        return 3 if self.task in ('gc8', 'gc10') else 2


class Rows(nn.Module):
    """One feature row per variable or vertex. S05 uses absolute training row tokens."""
    def __init__(self, task, width, scale=1., sites=16):
        super().__init__()
        self.task = task
        self.scale = scale
        self.sites = sites
        if task == 'sat':
            self.proj = nn.Linear(80, width)
            self.pos = nn.Embedding(16, width)
        else:
            self.proj = nn.Linear(60 if task == 'xor' else sites, width, bias=False)
            self.pos = nn.Parameter(torch.empty(sites, width))
            nn.init.normal_(self.pos, std=.15)

    def bind(self, batch):
        if batch.inputs.task != self.task:
            raise ValueError('incompatible task')
        dev = self.proj.weight.device
        if getattr(self, '_bound', None) is not batch.inputs or self.flat.device != dev:
            self._bound = batch.inputs
            self.flat = batch.inputs.features.flatten(0, 1).to(dev)
        return (batch.ix[:, None]*self.sites + torch.arange(self.sites)[None]).to(dev)

    def forward(self, ids):
        pos = .25*self.pos(torch.arange(16, device=ids.device)) if self.task == 'sat' else self.pos
        return (self.proj(self.flat[ids.long()].float()) + pos[None])/self.scale


class RecursiveAdapter(nn.Module):
    def loss(self, batch, y):
        logits, halt = self(batch, self.cycles)
        free = batch.pins.to(y.device) < 0
        correct = ((logits.argmax(-1) == y) | ~free).all(1).float()
        ce = v.stablemax_cross_entropy(logits, y, free)
        return ce.sum()/free.sum() + .25*F.binary_cross_entropy_with_logits(halt, correct)

    def decode(self, batch, cycles):
        return self(batch, cycles)[0].argmax(-1)


class STRM(RecursiveAdapter):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        c = SimpleNamespace(**v.config(recipe.task, recipe.model, recipe.variant))
        d = c.hidden_size
        self.registered = recipe.variant == 'source'
        self.cycles, self.grad_cycles = (15, 5) if self.registered else (4, 2)
        sat = recipe.task == 'sat'
        if sat:
            # S05 first built its old chain embedding, then replaced it. Preserve its RNG draw.
            nn.Embedding(11, d)
            self.blocks = nn.ModuleList(v.EnergyReasoningBlock(c) for _ in range(c.num_layers))
        else:
            self.rows = Rows(recipe.task, d, sites=recipe.sites)
            self.block = v.EnergyReasoningBlock(c)
        self.rope = v.RotaryEmbedding2D(d//c.num_heads, 1, 32 if self.registered else recipe.sites)
        self.register_buffer('start', torch.randn(d))
        self.register_buffer('rates', torch.logspace(0, -math.log10(49), d))
        self.read = (v.CastedLinear if sat else nn.Linear)(d//2, recipe.classes, bias=False)
        self.halt = nn.Linear(d//2, 1)
        if sat:
            self.emb = Rows(recipe.task, d)
        if self.registered:
            self.registers = nn.Parameter(torch.randn(16, d)*.02)

    def forward(self, batch: Batch, cycles):
        rows = self.emb if self.recipe.task == 'sat' else self.rows
        emb = rows(rows.bind(batch))
        if self.registered:
            emb = torch.cat((self.registers.expand(len(emb), -1, -1), emb), 1)
        state = self.start.expand_as(emb)
        rates = self.rates[None, None, :]
        if self.training:
            rates = rates.pow(1.5**torch.empty(len(emb), 1, 1, device=emb.device).uniform_(-1, 1))
        cs = self.rope()
        blocks = self.blocks if self.recipe.task == 'sat' else (self.block,)
        for i in range(cycles):
            with torch.set_grad_enabled(self.training and i >= cycles-self.grad_cycles):
                out = v.rms_norm(state, 1e-5) + emb
                for block in blocks:
                    out = block(cs, out)
                state = state + rates*(out-state)
        slow = v.rms_norm(state[..., state.shape[-1]//2:], 1e-5)
        return self.read(slow[:, -self.recipe.sites:]), self.halt(slow[:, 0]).flatten()


class TRM(RecursiveAdapter):
    """GRAM's two-state TRM with SAPFIR's input rows and four compact block calls."""
    def __init__(self, recipe):
        super().__init__()
        from experiments.S05.gram.trm import TinyRecursiveReasoningModel_ACTV1

        self.recipe = recipe
        self.cycles = 4
        self.net = TinyRecursiveReasoningModel_ACTV1(dict(
            batch_size=48, seq_len=recipe.sites, vocab_size=recipe.classes,
            puzzle_emb_ndim=0, puzzle_emb_len=0, num_puzzle_identifiers=1,
            H_cycles=2, L_cycles=1, H_layers=0, L_layers=1,
            hidden_size=32, expansion=2., num_heads=2, pos_encodings='rope',
            halt_max_steps=1, halt_exploration_prob=0., forward_dtype='float32',
        ))
        self.net.inner.embed_tokens = Rows(recipe.task, 32, self.net.inner.embed_scale, recipe.sites)

    def forward(self, batch, cycles):
        if cycles != self.cycles:
            raise ValueError('This TRM configuration uses four block calls')
        ids = self.net.inner.embed_tokens.bind(batch)
        data = dict(inputs=ids, puzzle_identifiers=ids.new_zeros(len(ids)))
        _, out = self.net(self.net.initial_carry(data), data)
        return out['logits'], out['q_halt_logits']


class EBR(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        c = v.config(recipe.task, recipe.model, recipe.variant)
        c.update(seq_len=recipe.sites, board_width=recipe.sites)
        self.cycles, self.segments = c['cycles'], c['halt_max_steps']
        # Override the training cap only. Keep the same decoding budget as the paired control.
        self.train_segments = recipe.train_segments or self.segments
        c['halt_max_steps'] = self.train_segments
        self.width, self.step_size = c['hidden_size'], c['step_size']
        net = v.EnergyReasoner(c)
        net.inner.lm_head = v.CastedLinear(self.width, recipe.classes, bias=False)
        net.inner.embed_tokens = Rows(recipe.task, self.width, net.inner.embed_scale, recipe.sites)
        self.head = v.LossHead(net, .25)
        self.carry = None
        self._training_panel = None

    def reset_carry(self):
        self.carry = None
        self._training_panel = None
        # The upstream loader ignores None. A new training panel must drop both trajectories.
        self.head.model.inner._challenger_z = None

    def loss(self, batch, y):
        ids = self.head.model.inner.embed_tokens.bind(batch)
        data = dict(inputs=ids, labels=y.masked_fill(batch.pins.to(y.device) >= 0, -100))
        if self.recipe.train_segments is not None and self.carry is not None and (
            self._training_panel is not batch.inputs or len(self.carry.steps) != len(y)
        ):
            self.reset_carry()
        if self.train_segments == 1 or self.carry is None:
            self.carry = self.head.initial_carry(data)
            if self.recipe.train_segments is not None:
                self._training_panel = batch.inputs
        self.carry, loss, *_ = self.head([], batch=data, carry=self.carry)
        return loss/len(y)

    def decode(self, batch, cycles):
        inner = self.head.model.inner
        ids = inner.embed_tokens.bind(batch)
        shape = (len(ids), self.recipe.sites, self.width)
        # Compact XOR used Gaussian starts. S05 used the author's truncated initializer.
        z = (torch.randn(shape) if self.recipe.variant == 'compact'
             else inner.fresh_states(shape, inner.lm_head.weight))
        plan = v.SegmentPlan(cycles=cycles, noise_scale=z.new_tensor(0.),
                             step_size=z.new_tensor(self.step_size))
        for _ in range(self.segments):
            z, logits, _, _ = inner.rollout(z, {'inputs': ids}, plan)
        return logits.argmax(-1)


class CRAM(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        self.recipe = recipe
        self.W0 = nn.Parameter(torch.zeros(120, 2, 2))
        self.D = nn.Parameter(torch.zeros(120, 1280 if recipe.task == 'sat' else 640, 2, 2))
        self.B = nn.Parameter(torch.zeros(16, 2))
        if recipe.task == 'xor':
            for key in ('hbar', 'ebar'):
                self.register_buffer(key, torch.tensor(float('nan')))

    def parameters_dict(self):
        return dict(W0=self.W0, D=self.D, B=self.B)

    def assemble(self, batch):
        if batch.inputs.task != self.recipe.task:
            raise ValueError('incompatible task')
        return v.cg.assemble(self.parameters_dict(), batch.pair_features())

    def loss(self, batch, y):
        if self.recipe.task == 'sat':
            return v.cg.pl_loss(self.parameters_dict(), batch.pair_features().to(y.device), y, 16)
        field = v.cg.fields(v.cg.pair_tensor(self.assemble(batch), 16), self.B, y)
        ce = F.cross_entropy(-field.transpose(1, 2), y, reduction='none')
        free = batch.pins.to(y.device) < 0
        return (ce*free).sum()/free.sum()


def build(recipe):
    return {'strm': STRM, 'trm': TRM, 'ebr': EBR, 'cram': CRAM}[recipe.model](recipe)
