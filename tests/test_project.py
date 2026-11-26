"""CPU-only checks for the numerical testbed and LLM protocol helpers."""
import math
import random
import unittest
from pathlib import Path

import numpy as np

import core
import experiments
import experiments_b
import experiments_c
import experiments_d
import experiments_e
from llm import si_llm


class TestNumerical(unittest.TestCase):
    def test_kepler_residual(self):
        m = np.linspace(0, np.pi, 501)
        for e in (0, 0.3, 0.8, 0.95):
            x = core.kepler_E(m, e)
            np.testing.assert_allclose(core.residual(x, m, e), 0, atol=1e-12)

    def test_mlp_training_and_copy(self):
        m = np.linspace(0, np.pi, 32)
        e = np.full_like(m, 0.2)
        y = core.kepler_E(m, e)
        model = core.MLP(sizes=(2, 16, 1), seed=7)
        initial = np.mean((model.predict(m, e) - y)**2)
        original = model.copy()
        for _ in range(100):
            model.step(m, e, y, lr=0.01)
        self.assertLess(np.mean((model.predict(m, e) - y)**2), initial)
        self.assertAlmostEqual(np.mean((original.predict(m, e) - y)**2), initial)

    def test_small_fixed_and_adaptive_runs(self):
        cfg = dict(core.DEFAULT, n_base=32, base_steps=4, n_round=24,
                   steps_round=2, batch=8, e_max=0.4, alpha=0.02)
        base = core.base_model(cfg, 0)
        grid = core.eval_grid(cfg, n_bands=4, n_per=8)
        fixed = core.run_fixed(cfg, delta_step=0.05, max_rounds=3, G=grid, base=base)
        adaptive = core.run_adaptive(cfg, max_steps=3, n_ref=20, G=grid, base=base)
        self.assertAlmostEqual(fixed['hist'][-1]['s'], 0.4)
        self.assertGreaterEqual(len(adaptive['hist']), 2)
        self.assertEqual(adaptive['commits'] + adaptive['rejects'], len(adaptive['hist']) - 1)
        self.assertTrue(all(math.isfinite(h['theta']) for h in adaptive['hist'][1:]))
        with self.assertRaisesRegex(ValueError, 'undefined'):
            core.run_adaptive(dict(cfg, alpha=1.0), max_steps=1, G=grid, base=base)

    def test_oracle_and_reach(self):
        m = np.linspace(0, np.pi, 16)
        e = np.full_like(m, 0.6)
        cfg = dict(core.DEFAULT, labels='oracle')
        y, has, stats = core.corrector(core.MLP(), m, e, cfg, np.random.default_rng(0))
        self.assertTrue(has.all())
        self.assertEqual(stats['acc_rate'], 1.0)
        np.testing.assert_allclose(core.residual(y, m, e), 0, atol=1e-12)
        self.assertAlmostEqual(core.reach([0.9, 0.7, 0.9], [0, 0.1, 0.2, 0.3]), 0.1)

    def test_expected_results_present(self):
        names = [t[1] for t in experiments.tasks()]
        for mod in (experiments_b, experiments_c, experiments_d, experiments_e):
            names += [t[0] for t in mod.tasks()]
        actual = {p.stem for p in (Path(__file__).resolve().parents[1] / 'results').glob('E*.json')}
        self.assertEqual(len(names), 351)
        self.assertEqual(set(names), actual)


class TestLLMHelpers(unittest.TestCase):
    def test_multiplication_ladder(self):
        rng = random.Random(2)
        for r, (da, db) in enumerate(si_llm.RUNGS):
            a, b = si_llm.sample_problem(r, rng)
            self.assertEqual((len(str(a)), len(str(b))), (da, db))
            self.assertEqual(si_llm.parse(si_llm.cot(a, b)), a*b)

    def test_verifiers(self):
        self.assertTrue(si_llm.make_verifier('exact')(12, 13, 156))
        self.assertFalse(si_llm.make_verifier('exact')(12, 13, 165))
        self.assertTrue(si_llm.make_verifier('mod9')(12, 13, 165))
        self.assertFalse(si_llm.make_verifier('mod9')(12, 13, 157))
        self.assertTrue(si_llm.make_verifier('none')(12, 13, 157))
        self.assertFalse(si_llm.make_verifier('none')(12, 13, None))

    def test_controller(self):
        self.assertEqual(si_llm.controller_stats(1, 1, 1, 0.02, 0.3), (None, None))
        theta, eps = si_llm.controller_stats(0.5, 0.5, 0.1, 0.02, 0.3)
        self.assertAlmostEqual(theta, 1e-3)
        self.assertAlmostEqual(eps, 1/9)
        self.assertGreater(si_llm.controller_stats(0.2, 0.5, 0.1, 0.02, 0.3)[0], 1)


if __name__ == '__main__':
    unittest.main()
