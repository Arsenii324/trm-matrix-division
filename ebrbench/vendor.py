"""Bind the pinned EBR operators and a private binary copy of the CRAM module."""
from pathlib import Path
import importlib.util
import sys
import yaml

from .tasks import ROOT

SOURCE = ROOT/'experiments/S05'
paths = [str(SOURCE/name) for name in ('ebr', 'cram')]
sys.path[:0] = paths
try:
    from models.energy import EnergyReasoner, SegmentPlan
    from models.attention import EnergyReasoningBlock
    from models.layers import CastedLinear, RotaryEmbedding2D, rms_norm
    from models.losses import stablemax_cross_entropy, LossHead
    import cram.graph_coloring_data
    for name in ('models.energy', 'models.attention', 'models.layers', 'models.losses', 'cram.graph_coloring_data'):
        if not Path(sys.modules[name].__file__).resolve().is_relative_to(SOURCE):
            raise ImportError(f'{name} already loaded from a different checkout')
    spec = importlib.util.spec_from_file_location('binary_cram', SOURCE/'cram/cram/cram_graph_coloring.py')
    cg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cg)
    cg.C = 2
finally:
    del sys.path[:len(paths)]


def config(task, model, recipe):
    c = yaml.safe_load((SOURCE/'ebr/config/arch/ebr.yaml').read_text())
    c.pop('loss')
    c.update(seq_len=16, vocab_size=11 if task=='sat' else 3, hidden_size=32, expansion=2.,
             num_layers=2 if task=='sat' else 1, num_heads=2, board_height=1, board_width=16,
             forward_dtype='float32', cycles=4, grad_cycles=2, randomize_min_cycles=4,
             reset_cycles_low=4, reset_cycles_high=4, halt_max_steps=1, halt_exploration_prob=0,
             step_size=48., step_size_low=32., step_size_high=56., noise_scale=.02, noise_cosine=False,
             microstep_ce=.25, energy_compile=False, attn_nograd_backend='math')
    if recipe in ('source', 'source1'):
        c.update(hidden_size=128 if model=='strm' else 96, num_heads=4, expansion=4.)
        if model=='ebr':
            c.update(cycles=9, grad_cycles=3, randomize_min_cycles=7, reset_cycles_low=5,
                     reset_cycles_high=8, halt_max_steps=3, halt_exploration_prob=.1,
                     step_size=100., step_size_low=80., step_size_high=100., noise_scale=.3,
                     microstep_ce=.5, late_nearest_ce_steps=3 if recipe=='source' else 0,
                     noisy_solution_init=recipe=='source', explore_rank_max_completions=4)
    return c
