"""Check imports and decoding on synthetic tensors, not benchmark accuracy."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from ebrbench.decoders import calibrate
from ebrbench.models import Recipe, build
from ebrbench.runner import predict
from ebrbench.tasks import Inputs, Targets


class AdapterSmoke(unittest.TestCase):
    def test_cpu_decoders_keep_given_bits(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(43677)
        features = torch.randn((2, 16, 60), generator=rng)
        pins = torch.tensor([[0, 1] + [-1] * 14, [1, 0] + [-1] * 14])
        train = SimpleNamespace(
            inputs=Inputs('xor', 'train', features, pins),
            train=Targets(torch.arange(2), pins.clamp_min(0)),
        )
        inputs = Inputs('xor', 'demo', features, pins)
        for name, steps in [('strm', 4), ('ebr', 4), ('cram', 32)]:
            with self.subTest(model=name):
                model = build(Recipe('xor', name, 'compact'))
                if name == 'cram':
                    with torch.no_grad():
                        model.W0.fill_(0.25)
                    calibrate(model, train)
                result = predict(model, inputs, 42, steps)
                self.assertEqual(result.bits.shape, (2, 16))
                np.testing.assert_array_equal(result.bits[:, :2], pins[:, :2])
                self.assertTrue((result.work == steps).all())
                self.assertTrue(model.training)
