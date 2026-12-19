"""Mechanism tests independent of archived runs and of all graph-coloring test sets."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from ebrbench.coloring_reset import ResetTrainer
from ebrbench.coloring_segment_eval import checkpoints
from ebrbench.coloring_segments import CAP, SegmentTrainer
from ebrbench.coloring_train import RecordedTrainer, inputs, state_digest, training_data
from ebrbench.models import Recipe, build
from ebrbench.runner import predict
from scripts.verify_coloring_segments import grade, verify_schedule


class CarryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.n = 8
        self.graphs = np.zeros((24, 8, 8), np.uint8)
        for k, graph in enumerate(self.graphs):
            for i in range(5):
                if k & (1 << i):
                    graph[i, i + 1] = graph[i + 1, i] = 1
        self.y = (np.arange(8)[None] + np.arange(24)[:, None]) % 3
        self.data = training_data(self.graphs, self.y)
        self.recipe = Recipe("gc8", "ebr", "compact", train_segments=CAP)

    def test_training_extension_is_opt_in(self):
        for task, model, cap in [
            ("gc8", "trm", 4),
            ("gc8", "strm", 4),
            ("xor", "ebr", 4),
            ("gc8", "ebr", 0),
            ("gc10", "ebr", 1.5),
        ]:
            with self.assertRaises(ValueError):
                Recipe(task, model, "compact", train_segments=cap)
        base = RecordedTrainer(Recipe("gc8", "ebr", "compact"), self.data, 11)
        base.draws = []
        start = state_digest(base.model)
        loss = base.update()
        digest = state_digest(base.model)
        alt = SegmentTrainer(self.recipe, self.data, 11)
        self.assertEqual(start, state_digest(alt.model))
        self.assertEqual(alt.update(), loss)
        self.assertEqual(state_digest(alt.model), digest)
        np.testing.assert_array_equal(base.draws, alt.draws)
        self.assertEqual(base.model.train_segments, 1)
        self.assertEqual((alt.model.train_segments, alt.model.segments), (4, 1))
        self.assertEqual(alt.model.head.model.config.grad_cycles, 2)

    def test_partial_resets_detach_and_rebinding_at_validation(self):
        t = SegmentTrainer(self.recipe, self.data, 29)

        # Force alternating early stops in the first segment. All other rows stop at the cap.
        def stopping(steps, convergence):
            return ((torch.arange(len(steps)) % 2 == 0) & (steps == 1)) | (steps == CAP)

        with patch.object(t.model.head.model, "_halted", stopping):
            t.update()
            first = t.model.carry
            z0 = first.inner_carry.z.clone()
            rng = torch.get_rng_state()
            test = inputs(self.graphs[::-1].copy(), "dev")
            pred = predict(t.model, test, 2106, 4)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(torch.equal(z0, t.model.carry.inner_carry.z))
            self.assertTrue((pred.work == 4).all())
            self.assertTrue(t.model.training)
            for _ in range(4):
                t.update()
        for i, (active, steps, halted) in enumerate(t.rows):
            np.testing.assert_array_equal(steps[::2], 1)
            np.testing.assert_array_equal(steps[1::2], i % 4 + 1)
            np.testing.assert_array_equal(active[::2], t.draws[i][::2])
            np.testing.assert_array_equal(active[1::2], t.draws[i // 4 * 4][1::2])
        self.assertFalse(t.model.carry.inner_carry.z.requires_grad)
        self.assertIsNone(t.model.carry.inner_carry.z.grad_fn)
        self.assertIsNone(t.inner._challenger_z.grad_fn)

    def test_restarts_for_new_training_graph_table_or_batch_size(self):
        t = RecordedTrainer(self.recipe, self.data, 53)
        t.draws = []
        t.update()
        other = training_data(self.graphs[::-1].copy(), self.y[::-1].copy())
        for size in (48, 7):
            ix = torch.arange(size) % len(self.graphs)
            t.model.loss(other.inputs.batch(ix), other.train.y[ix])
            self.assertTrue((t.model.carry.steps == 1).all())
            self.assertTrue(torch.equal(t.model.carry.current_data["labels"], other.train.y[ix]))
        t.model.reset_carry()
        self.assertIsNone(t.model.carry)
        self.assertIsNone(t.model.head.model.inner._challenger_z)

    def test_eval_is_independent_of_training_carry(self):
        t = SegmentTrainer(self.recipe, self.data, 11)
        for _ in range(3):
            t.update()
        fresh = build(Recipe("gc8", "ebr", "compact"))
        fresh.load_state_dict(t.model.state_dict(), strict=True)
        test = inputs(self.graphs, "test")
        np.testing.assert_array_equal(
            predict(t.model, test, 2106, 4).bits, predict(fresh, test, 2106, 4).bits
        )

    def test_actual_control_keeps_every_row_but_resets_the_state(self):
        treatment = SegmentTrainer(self.recipe, self.data, 11)
        first = state_digest(treatment.model)
        losses = [treatment.update() for _ in range(9)]
        active, segment, halted = (torch.stack(x).numpy() for x in zip(*treatment.rows))
        control = ResetTrainer(Recipe("gc8", "ebr", "compact"), self.data, 11, schedule=active)
        self.assertEqual(state_digest(control.model), first)
        for i in range(len(active)):
            loss = control.update()
            if not i:
                self.assertEqual(loss, losses[0])
            self.assertTrue(control.model.carry.halted.all())
            self.assertTrue((control.model.carry.steps == 1).all())
        offered, replay = np.stack(treatment.draws), np.stack(control.draws)
        self.assertTrue((active != offered).any())
        verify_schedule(offered, active, segment, halted, replay)
        replay[1, 2] = (replay[1, 2] + 1) % len(self.graphs)
        with self.assertRaises(AssertionError):
            verify_schedule(offered, active, segment, halted, replay)
        self.assertNotEqual(state_digest(control.model), state_digest(treatment.model))

    def test_fixed_readouts_match_single_and_two_segment_decodes(self):
        model = build(self.recipe)
        test = inputs(self.graphs, "test")
        observed = checkpoints(model, test)
        self.assertEqual(observed.shape, (4, len(self.graphs), 8))
        self.assertEqual(model.segments, 1)
        np.testing.assert_array_equal(observed[0], predict(model, test, 2106, 4).bits)
        np.testing.assert_array_equal(observed[1], predict(model, test, 2106, 8).bits)

    def test_independent_edge_grader_counts_each_edge_once(self):
        ok, errors = grade(self.graphs, self.y)
        self.assertTrue(ok.all())
        self.assertEqual(errors, 0)
        y = self.y.copy()
        y[0, 0] = 3
        y[1, 1] = y[1, 0]
        ok, errors = grade(self.graphs, y)
        self.assertEqual(errors, 1)
        self.assertEqual(np.flatnonzero(~ok).tolist(), [0, 1])
