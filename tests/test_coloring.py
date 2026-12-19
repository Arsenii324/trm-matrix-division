"""CPU correctness checks independent of the downloaded GRAM panels."""
import unittest

import numpy as np
import torch

from ebrbench.coloring_data import REPEATS, STRICT, grade, matched_panel, strict_holdout, structure_ids
from ebrbench.coloring_eval import summarize_draws
from ebrbench.coloring_train import MODELS, SEEDS, SIZES, RecordedTrainer, inputs, state_digest, training_data
from ebrbench.models import Recipe, build
from ebrbench.runner import predict


class ColoringTests(unittest.TestCase):
    def test_strict_holdout_keeps_classes_whole_and_matches_size(self):
        labels = np.repeat(np.arange(1, 38), [1] * 21 + [2] * 9 + [3, 3, 4, 4, 9, 28, 13])
        sets = set()
        for draw in range(1, 6):
            held, attempt = strict_holdout(labels, 8, draw, 4, 5)
            replay, count = strict_holdout(labels[::-1], 8, draw, 4, 5)
            np.testing.assert_array_equal(held, replay)
            self.assertEqual(attempt, count)
            dev = np.isin(labels, held)
            self.assertEqual(dev.sum(), 5)
            self.assertEqual((~dev).sum(), 98)
            self.assertEqual(len(set(labels[dev])), 4)
            self.assertTrue(set(labels[dev]).isdisjoint(labels[~dev]))
            sets.add(frozenset(held))
        self.assertEqual(len(sets), 5)
        with self.assertRaises(ValueError):
            strict_holdout(labels, 8, 1, 4, 3)

    def test_matched_sample_keeps_targets_and_holdouts(self):
        source = dict(train=np.arange(80).reshape(20, 2, 2), y=np.arange(40).reshape(20, 2),
                      train_rows=np.arange(20) * 7, train_group=np.arange(20) % 4,
                      dev=np.arange(8).reshape(2, 2, 2), dev_rows=np.array([5, 6]),
                      dev_group=np.array([1, 2]), test=np.zeros((1, 2, 2)), test_group=np.array([3]))
        for n in (8, 10):
            sample = matched_panel(source, n, 9)
            idx = sample["standard_indices"]
            self.assertEqual(len(idx), 9)
            self.assertEqual(len(np.unique(idx)), 9)
            for key in ("train", "train_rows", "y", "train_group"):
                np.testing.assert_array_equal(sample[key], source[key][idx])
            for key in ("dev", "dev_rows", "dev_group", "test", "test_group"):
                np.testing.assert_array_equal(sample[key], source[key])
            other = matched_panel(dict(source, test_group=np.array([99])), n, 9)
            np.testing.assert_array_equal(idx, other["standard_indices"])
            draws = {frozenset(idx)}
            for i in range(1, 6):
                repeated = matched_panel(source, n, 9, i)
                self.assertEqual(repeated["draw"], i)
                new = repeated["standard_indices"]
                expected = np.random.default_rng([20261219, n, i]).choice(20, 9, replace=False)
                np.testing.assert_array_equal(new, expected)
                draws.add(frozenset(new))
            self.assertEqual(len(draws), 6)
        with self.assertRaises(ValueError):
            matched_panel(source, 8, 21)

    def test_subset_means_and_within_subset_variation(self):
        centers = dict(zip(REPEATS, [10, 20, 30, 40, 50], strict=True))
        centers.update(dict(zip(STRICT, [10, 15, 20, 25, 30], strict=True)))
        centers.update(standard=75, matched=90, disjoint=30)
        records = [dict(vertices=n, model=m, checkpoint=kind, regime=name, seed=seed,
                        solved=center + j - 1, total=100)
                   for n in SIZES for m in MODELS for kind in ("final", "dev")
                   for name, center in centers.items() for j, seed in enumerate(SEEDS)]
        result = list(summarize_draws(records))
        self.assertEqual(len(result), 12)
        for r in result:
            self.assertEqual(r["fits"], 15)
            self.assertEqual(r["mean_pct"], 30)
            self.assertEqual(r["pilot_pct"], 90)
            self.assertEqual(r["with_pilot_mean_pct"], 40)
            self.assertEqual(r["within_draw_sd_pp"], 1)
            self.assertAlmostEqual(r["draw_sd_pp"], np.sqrt(250), places=4)
            self.assertEqual(r["minus_standard_pp"], -45)
            self.assertEqual([r[k + "_disjoint"] for k in ("above", "equal", "below")], [2, 1, 2])
        for r in summarize_draws(records, STRICT):
            self.assertEqual(r["fits"], 15)
            self.assertEqual(r["mean_pct"], 20)
            self.assertEqual(r["random_mean_pct"], 30)
            self.assertEqual(r["random_minus_disjoint_pp"], 10)
            self.assertEqual(r["pilot_pct"], 30)
            self.assertAlmostEqual(r["with_pilot_mean_pct"], 130 / 6, places=4)
            self.assertAlmostEqual(r["draw_sd_pp"], np.sqrt(62.5), places=4)
            self.assertEqual(r["within_draw_sd_pp"], 1)
            self.assertEqual(r["random_within_draw_sd_pp"], 1)
        with self.assertRaises(ValueError):
            list(summarize_draws(records + records[:1]))

    def test_only_legal_colors_and_edges_matter(self):
        triangle = np.ones((3, 3), dtype=np.uint8) - np.eye(3, dtype=np.uint8)
        adj = np.repeat(triangle[None], 4, axis=0)
        y = np.array([[0, 1, 2], [2, 0, 1], [1, 1, 1], [0, 1, 3]])
        ok, clashes = grade(adj, y)
        np.testing.assert_array_equal(ok, [True, True, False, False])
        np.testing.assert_array_equal(clashes, [0, 0, 3, 0])
        with self.assertRaises(ValueError):
            grade(adj, y[:, :-1])

    def test_equal_degrees_do_not_imply_isomorphism(self):
        cycle = np.roll(np.eye(6, dtype=np.uint8), 1, axis=1)
        cycle = cycle + cycle.T
        triangles = np.kron(np.eye(2), np.ones((3, 3)) - np.eye(3))
        order = [1, 4, 3, 5, 0, 2]
        labels = structure_ids([cycle, cycle[order][:, order], triangles])
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])

    def test_paired_updates_and_reloading(self):
        torch.set_num_threads(1)
        for n in (8, 10):
            adj = np.zeros((6, n, n), dtype=np.uint8)
            for k in range(6):
                adj[k, k, k+1] = adj[k, k+1, k] = 1
            y = np.tile(np.arange(n) % 3, (6, 1))
            train, test = training_data(adj, y), inputs(adj, "dev")
            batches = []
            for name in MODELS:
                with self.subTest(n=n, model=name):
                    recipe = Recipe(f"gc{n}", name, "compact")
                    trainer = RecordedTrainer(recipe, train, 11)
                    trainer.draws = []
                    before = state_digest(trainer.model)
                    self.assertTrue(np.isfinite(trainer.update()))
                    self.assertNotEqual(before, state_digest(trainer.model))
                    batches.append(trainer.draws[0])
                    rng = torch.get_rng_state()
                    result = predict(trainer.model, test, 2106, 4)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(result.bits.shape, y.shape)
                    self.assertTrue(np.isin(result.bits, [0, 1, 2]).all())
                    replay = build(recipe)
                    replay.load_state_dict(trainer.model.state_dict(), strict=True)
                    np.testing.assert_array_equal(predict(replay, test, 2106, 4).bits, result.bits)
            for draw in batches[1:]:
                np.testing.assert_array_equal(draw, batches[0])
