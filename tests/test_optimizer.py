import json
import tempfile
import unittest
from pathlib import Path

from optimizer.search import (
    ALL_SPACE,
    REGTILE_SPACE,
    SHARED_SPACE,
    SPACE,
    Candidate,
    bootstrap_ratio_ci,
    get_space,
    optimization_history,
    optimize,
    propose,
)


class OptimizerTests(unittest.TestCase):
    def test_unique_search_spaces(self):
        self.assertEqual(len(SPACE), 18)
        self.assertEqual(len(SHARED_SPACE), 18)
        self.assertEqual(len(REGTILE_SPACE), 32)
        self.assertEqual(len(ALL_SPACE), 50)
        self.assertEqual(len({c.key for c in ALL_SPACE}), 50)
        with self.assertRaises(ValueError):
            Candidate(4, 16, True)
        with self.assertRaises(ValueError):
            Candidate.regtile(32, 64, 8, True, False)

    def test_propose_deterministic_and_no_repeat(self):
        self.assertEqual(propose([], 42), Candidate(16, 16, True))
        history = [
            {
                "candidate": Candidate(16, 16, True).to_dict(),
                "ms": 1.0,
                "correct": True,
            }
        ]
        self.assertEqual(propose(history, 42), propose(history, 42))
        self.assertNotEqual(propose(history, 42), Candidate(16, 16, True))

    def test_propose_regtile_and_random_policy(self):
        reg_space = get_space("regtile")
        c0 = propose([], 42, space=reg_space, policy="surrogate")
        self.assertEqual(c0.family, "regtile")
        r0 = propose([], 42, space=reg_space, policy="random")
        r1 = propose([], 42, space=reg_space, policy="random")
        self.assertEqual(r0, r1)
        self.assertIn(r0, reg_space)

    def test_bootstrap_ratio_ci_paired(self):
        base = [10.0, 10.2, 9.8, 10.1, 9.9]
        cand = [2.0, 2.04, 1.96, 2.02, 1.98]
        ci = bootstrap_ratio_ci(base, cand, n_resamples=500, seed=7)
        self.assertTrue(ci["paired"])
        self.assertAlmostEqual(ci["point"], 5.0, places=3)
        self.assertAlmostEqual(ci["ci95_low"], 5.0, places=2)
        self.assertAlmostEqual(ci["ci95_high"], 5.0, places=2)

    def test_run_surrogate_search_and_history(self):
        seen = []

        def evaluator(c):
            seen.append(c.key)
            ms = 1.0 + c.tile / 256.0 + c.bk / 512.0 + (0.04 if c.unroll else 0)
            return {
                "candidate": c.to_dict(),
                "correct": True,
                "ms": ms,
                "gflops": 100 / ms,
                "max_abs_error": 0.001,
                "max_scaled_error": 0.001,
            }

        def baseline():
            return {
                "gpu": "MOCK GPU - NOT REAL",
                "compute_capability": "0.0",
                "kernels": {n: {"ms": ms, "correct": True} for n, ms in [("naive", 5.0), ("tiled", 2.0), ("cublas", 0.5)]},
            }

        with tempfile.TemporaryDirectory() as tmp:
            logs = []
            result = optimize(
                size=256,
                budget=8,
                confirmations=2,
                seed=23,
                family="shared",
                evaluator=evaluator,
                baseliner=baseline,
                output_dir=tmp,
                progress=lambda i, n, r: logs.append(i),
            )
            self.assertEqual(len(result["trials"]), 8)
            self.assertEqual(len(set(seen[:8])), 8)
            self.assertEqual(logs, list(range(1, 9)))
            self.assertTrue(result["winner"])
            self.assertEqual(len(result["winner"]["samples_ms"]), 2)
            self.assertEqual(len(optimization_history(output_dir=tmp)), 1)
            self.assertEqual(json.loads(next(Path(tmp).glob("*.json")).read_text()), result)
            self.assertLess(result["speedup_vs_cublas"], 1)

    def test_run_regtile_search_mock(self):
        def evaluator(c):
            ms = 0.5 + (0.2 if not c.vec4 else 0.0) + (0.1 if not c.dbuf else 0.0) + (0.15 if c.bm == 64 else 0.0)
            return {
                "candidate": c.to_dict(),
                "correct": True,
                "ms": ms,
                "gflops": 2000.0 / ms,
                "max_abs_error": 1e-5,
                "max_scaled_error": 1e-4,
                "num_regs": 128,
                "theoretical_occupancy": 0.33,
            }

        baseline = lambda: {
            "gpu": "MOCK GPU - NOT REAL",
            "compute_capability": "0.0",
            "kernels": {"naive": {"ms": 10.0}, "tiled": {"ms": 3.0}, "cublas": {"ms": 0.4}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = optimize(
                size=1024,
                budget=10,
                confirmations=2,
                family="regtile",
                policy="surrogate",
                evaluator=evaluator,
                baseliner=baseline,
                output_dir=tmp,
            )
            self.assertEqual(res["family"], "regtile")
            self.assertEqual(res["search_space"], 32)
            self.assertTrue(res["winner"]["candidate"]["key"].startswith("rt-"))

    def test_reject_incorrect_candidate(self):
        def evaluator(c):
            return {"candidate": c.to_dict(), "correct": False, "ms": 1.0, "gflops": 100.0}

        baseline = lambda: {
            "gpu": "mock",
            "compute_capability": "0.0",
            "kernels": {"cublas": {"ms": 1}, "tiled": {"ms": 2}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = optimize(size=128, budget=2, confirmations=1, evaluator=evaluator, baseliner=baseline, output_dir=tmp)
            self.assertIsNone(d["winner"])
            self.assertEqual(d["valid_count"], 0)

    def test_invalid_parameters(self):
        for kwargs in (
            {"budget": 19, "family": "shared"},
            {"budget": 33, "family": "regtile"},
            {"budget": 0},
            {"size": 64},
            {"iterations": 0},
            {"seed": -1},
            {"confirmations": 0},
            {"family": "bogus"},
            {"policy": "rl"},
            {"dist": "bogus"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    optimize(**kwargs)


if __name__ == "__main__":
    unittest.main()
