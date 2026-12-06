"""Analytical LP cases and regression against the published M4 coefficients."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from m5_model import (ROOT, build_caps, budget_rows, load_parameters, solve,
                      switching_measure)


def toy(demand=(10., 10.)):
    return dict(q=np.array([[[1.], [.5]]]), c=np.array([[[1.], [.1]]]),
                d=np.array([demand]), p=np.array([1.]),
                qh=np.array([[1., .5]]), ch=np.array([[1., .1]]),
                cats=["toy"], models=["quality", "cheap"], ref=0)


class AnalyticalTests(unittest.TestCase):
    def test_binding_budget_has_known_half_and_half_solution(self):
        P = toy((10., 20.))
        result, X = solve(P, alpha=.55, lam=0, beta=.1)
        self.assertEqual(result["status"], "optimal")
        np.testing.assert_allclose(X[0, 0], [5, 10], atol=1e-7)
        self.assertAlmostEqual(result["expected_error_count"], 7.5)
        self.assertAlmostEqual(result["expected_api_usd"], 16.5)
        self.assertAlmostEqual(result["routing_share_L1_change"], 0)
        self.assertEqual(len(result["binding_budgets"]), 2)
        self.assertTrue(all(b["shadow_price_loss_per_usd"] > 0 for b in result["binding_budgets"]))

    def test_share_stability_does_not_charge_growing_volume(self):
        P = toy((10., 20.))
        X = np.array([[[5., 10.], [5., 10.]]])
        self.assertAlmostEqual(switching_measure(X, P["d"], "share"), 0)
        self.assertAlmostEqual(switching_measure(X, P["d"], "volume"), 10)
        result, _ = solve(P, alpha=.55, lam=0, beta=.1, switch_mode="volume")
        self.assertAlmostEqual(result["switching_measure"], 10)
        self.assertAlmostEqual(result["objective"], 8.5)

    def test_beta_zero_reports_actual_routing_change(self):
        P = toy()
        caps = np.array([[5.5], [1.]])
        result, X = solve(P, lam=0, beta=0, caps=caps)
        self.assertAlmostEqual(result["objective"], 7.5)
        self.assertAlmostEqual(result["routing_share_L1_change"], 10)
        self.assertAlmostEqual(result["switching_measure"], 10)
        self.assertAlmostEqual(result["switching_measure"], switching_measure(X, P["d"]))
        stable, _ = solve(P, lam=0, beta=1, caps=caps)
        self.assertAlmostEqual(stable["objective"], 10)
        self.assertAlmostEqual(stable["switching_measure"], 0)

    def test_zero_budget_is_infeasible_and_frozen_caps_are_respected(self):
        result, X = solve(toy(), caps=np.zeros((2, 1)))
        self.assertEqual(result["status"], "infeasible")
        self.assertIsNone(X)
        P = toy()
        frozen = np.array([[5.5], [5.5]])
        result, X = solve(P, alpha=0, lam=0, caps=frozen)
        self.assertEqual(result["status"], "optimal")
        for row in budget_rows(P, X, frozen):
            self.assertAlmostEqual(row["spend_usd"], row["cap_usd"])

    def test_equal_period_caps_preserve_daily_expected_budget(self):
        P = toy((10., 20.))
        P["q"] = np.repeat(P["q"], 2, axis=2)
        P["c"] = np.array([[[1., 2.], [.1, .2]]])
        P["p"] = np.array([.25, .75])
        original = build_caps(P)
        equal = build_caps(P, mode="equal_per_scenario")
        single = build_caps(P, mode="single_cap")
        np.testing.assert_allclose(equal.sum(axis=0), original.sum(axis=0))
        self.assertAlmostEqual(float(single.sum(axis=0) @ P["p"]), float(original.sum(axis=0) @ P["p"]))
        self.assertTrue(np.all(single == single[0, 0]))
        changed = {**P, "d": P["d"] * 2}
        np.testing.assert_allclose(build_caps(changed, reference_demand=P["d"]), original)

    def test_invalid_inputs_are_rejected(self):
        for field, value in [("d", np.array([[0., 10.]])),
                             ("c", np.array([[[np.nan], [.1]]])),
                             ("q", np.array([[[1.1], [.5]]]))]:
            P = toy()
            P[field] = value
            with self.assertRaises(ValueError):
                solve(P)
        with self.assertRaises(ValueError):
            solve(toy(), caps=np.ones((1, 1)))
        with self.assertRaises(ValueError):
            solve(toy(), beta=-1)


class PublishedM4Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = load_parameters(ROOT)

    def test_exact_split_and_bootstrap_reconstruction(self):
        manifest = pd.read_csv(ROOT / "results/split_manifest.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(self.P["split"]), manifest)
        coefficients = pd.read_csv(ROOT / "results/scenario_parameters.csv")
        for row in coefficients.itertuples():
            k = self.P["cats"].index(row.category)
            m = self.P["models"].index(row.model)
            self.assertAlmostEqual(self.P["q"][k, m, row.scenario], row.quality, places=14)
            self.assertAlmostEqual(self.P["c"][k, m, row.scenario], row.cost_usd, places=14)
        self.assertAlmostEqual(self.P["d"].sum(), 710)

    def test_highs_reproduces_published_m4_solution(self):
        expected = json.loads((ROOT / "results/summary.json").read_text())
        result, X = solve(self.P)
        self.assertEqual(result["status"], "optimal")
        for key in ["objective", "expected_error_count", "expected_api_usd", "expected_accuracy",
                    "heldout_expected_accuracy", "routing_share_L1_change"]:
            self.assertAlmostEqual(result[key], expected[key], delta=1e-7, msg=key)
        self.assertEqual(result["variables"], 120)
        self.assertEqual(result["constraints"], 72)
        self.assertLess(result["checks"]["max_demand_residual"], 1e-7)
        self.assertLess(result["checks"]["max_calibration_budget_violation_usd"], 1e-8)
        self.assertIsNotNone(X)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
