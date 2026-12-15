"""Synthetic fixtures only. No simulator, original pilot outcomes or real runs."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from implementations.onward import inference as inf


def synthetic(split="dev"):
    plan = pd.read_csv(inf.PLAN, dtype={"key128": str})
    plan = plan.loc[plan["split"] == split]
    d = plan.loc[plan.index.repeat(len(inf.ARMS))].reset_index(drop=True)
    d["policy"] = np.tile(inf.ARMS, len(plan))
    rng = np.random.default_rng(41)
    d[inf.CONN] = np.repeat(rng.random(len(plan)) < .8, 8).astype(int)
    d["delivered"] = (rng.random(len(d)) < .65).astype(int)
    d["delivery_ms"] = np.where(d.delivered, rng.integers(20, 120, len(d)), np.nan)
    d["deadline_met"] = (d.delivery_ms <= 100).astype(int)
    d["tx_total_bytes"] = rng.integers(500, 1000, len(d))
    d["control_bytes"] = 123
    d["terminal_reason"] = np.where(d.delivered, "ok", "expired")
    return d


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = synthetic()

    def test_invalid_pairs_and_outcomes(self):
        d = self.dev
        with self.assertRaises(ValueError):
            inf.validate(d.iloc[8:], "dev")
        for col, value in [("policy", "local_R"), ("policy", "bogus"), ("key128", "0" * 32),
                           ("replicate", 12), ("population", "ordinary"), ("generator", "B"),
                           (inf.CONN, 1 - d.loc[0, inf.CONN]), ("delivered", 2),
                           ("deadline_met", 1 - d.loc[0, "deadline_met"]), ("control_bytes", 1001),
                           ("delivery_ms", -1), ("delivery_ms", np.inf), ("terminal_reason", "")]:
            with self.subTest(col=col):
                changed = d.copy()
                changed.loc[0, col] = value
                with self.assertRaises(ValueError):
                    inf.validate(changed, "dev")

    def test_exact_resampling_matches_loop(self):
        cell = self.dev.iloc[:25 * 8]
        result = inf.bootstrap_cell(cell, np.random.default_rng(4), 30)
        rng = np.random.default_rng(4)
        y = cell.delivered.to_numpy().reshape(-1, 8)
        c = cell[inf.CONN].to_numpy().reshape(-1, 8)[:, 0].astype(bool)
        for t in range(31):
            ids = np.arange(25) if not t else rng.integers(25, size=25, dtype=np.int32)
            np.testing.assert_allclose(result[t, 0], y[ids][c[ids]].mean(axis=0))
            np.testing.assert_allclose(result[t, 2], y[ids].mean(axis=0))
            np.testing.assert_allclose(result[t, 3], cell.tx_total_bytes.to_numpy().reshape(-1, 8)[ids].mean(axis=0))

    def test_optional_ledger_and_endpoints(self):
        d = self.dev.assign(source=1, destination=4, backtracks=0)
        d["data_and_ack_bytes"] = d.tx_total_bytes - d.control_bytes
        _, t = inf.analyze(d, "dev", 40)
        self.assertTrue(t["methods"].mean_backtracks.eq(0).all())
        for col in ("source", "destination", "data_and_ack_bytes"):
            bad = d.copy()
            bad.loc[0, col] += 1
            with self.assertRaises(ValueError):
                inf.validate(bad, "dev")

    def test_weights_cost_deadline_and_interaction(self):
        d = self.dev.copy()
        a = d.generator == "A"
        d[inf.CONN] = (a | (d.replicate < 10)).astype(int)
        d["delivered"] = ((d.policy == "set1_R") & a | (d[inf.CONN] == 0)).astype(int)
        d["delivery_ms"] = np.where(d.delivered, 100, np.nan)
        d["deadline_met"] = d.delivered
        d["tx_total_bytes"] = np.where(a | (d.policy == "set1_R"), 500, 1500)
        report, t = inf.analyze(d, "dev", 30)
        m = t["methods"].query("policy=='set1_R'").iloc[0]
        self.assertEqual(m.connected_pdr, .5)  # pooled would be 25/35
        self.assertAlmostEqual(m.ddr, .8)
        self.assertAlmostEqual(m.pdr, .8)
        self.assertEqual(m.delivery_ms_p95, 100)
        self.assertEqual(t["primary"].query("metric=='tx_ratio'").iloc[0].estimate, .5)
        self.assertEqual(t["primary"].query("metric=='connected_pdr'").iloc[0].n_higher, 100)
        self.assertAlmostEqual(t["secondary"].query("contrast=='interaction' and metric=='ddr'").iloc[0].estimate, .5)
        self.assertEqual(report["diagnostic_iut"], "hold")
        self.assertEqual(report["decision"], "not_confirmatory")
        self.assertEqual(t["failures"].failures.sum(), (d.delivered == 0).sum())

    def test_undefined_and_degenerate_do_not_pass(self):
        d = self.dev.copy()
        d.loc[:199, inf.CONN] = 0
        d.loc[:7, inf.CONN] = 1
        d["tx_total_bytes"] = d["control_bytes"] = 0
        _, t = inf.analyze(d, "dev", 100)
        ci = t["primary"].iloc[0]
        self.assertLess(ci.valid_reps, 100)
        self.assertGreater(ci.valid_reps, 0)
        self.assertEqual(ci.gate, "hold")
        self.assertTrue(t["primary"].query("metric=='tx_ratio'").gate.eq("hold").all())
        self.assertEqual(inf.gate(inf.interval(np.ones(10)), .005), "hold")
        self.assertEqual(inf.gate(dict(status="ok", lower95=.005, upper95=.02), .005), "hold")

    def test_rules_and_power(self):
        ci = dict(status="ok", lower95=.01, upper95=.02)
        self.assertEqual(inf.gate(ci, .005), "pass")
        self.assertEqual(inf.gate(ci, .005, upper=True), "reject")
        self.assertEqual(inf.gate(ci, 1.1, upper=True), "pass")
        self.assertEqual(inf.gate(ci, .03), "reject")
        self.assertEqual(inf.joint(["pass"] * 6), "adopt")
        self.assertEqual(inf.joint(["pass"] * 5 + ["hold"]), "hold")
        self.assertEqual(inf.joint(["hold"] * 5 + ["reject"]), "reject")
        self.assertEqual([inf.required_keys(*args) for args in inf.EXAMPLES.values()], [3199, 7997, 1440])
        self.assertIsNone(inf.required_keys(.2, 0))
        rows = [dict(population=p, V=.2, gap=.03) for p in inf.POPS for _ in range(3)]
        self.assertEqual(inf.power_plan(rows)["total"], 6400)
        rows[0]["gap"] = .001
        self.assertEqual(inf.power_plan(rows)["action"], "stop_redesign")
        rows[0]["gap"] = -.01
        self.assertEqual(inf.power_plan(rows)["action"], "stop_redesign")
        np.testing.assert_allclose(inf.holm([.02, np.nan, .01, .03]), [.06, np.nan, .04, .06])

    def test_split_separation_row_order_and_policy_pairing(self):
        sizing = synthetic("sizing")
        both = pd.concat([self.dev, sizing], ignore_index=True).sample(frac=1, random_state=2)
        summary, t = inf.analyze(both, "sizing", 60)
        self.assertEqual(summary["keys"], 1600)
        self.assertEqual(summary["decision"], "not_confirmatory")
        self.assertIn("sizing", summary)
        ref, rt = inf.analyze(sizing, "sizing", 60)
        self.assertEqual(summary, ref)
        for key in t:
            pd.testing.assert_frame_equal(t[key], rt[key])
        c = synthetic("confirm")
        result, t = inf.analyze(c, "confirm", 10)
        self.assertEqual(result["decision"], "hold")
        self.assertNotIn("sizing", result)
        self.assertEqual(result["keys"], 12000)
        self.assertEqual(len(t["primary"]), 6)
        self.assertEqual(len(t["strata"]), 128)

    def test_positive_fixture_cannot_promote_dev_or_sizing(self):
        for split in ("dev", "sizing", "confirm"):
            d = synthetic(split)
            # A fixed large synthetic effect with within-stratum variation in each metric.
            won = (d.policy == "set1_R") & (d.replicate % 2 == 1)
            d["delivered"] = d["deadline_met"] = won.astype(int)
            d["delivery_ms"] = np.where(won, 50, np.nan)
            d["terminal_reason"] = np.where(won, "delivered", "no_exit")
            d.loc[d.policy == "local_R", "tx_total_bytes"] += 200
            report, t = inf.analyze(d, split, 200 if split != "confirm" else 20000)
            self.assertTrue(t["primary"].gate.eq("pass").all())
            self.assertEqual(report["decision"], "adopt" if split == "confirm" else "not_confirmatory")
            self.assertTrue(t["methods"].query("policy=='local_R'").delivery_ms_p95.isna().all())

    def test_gzip_cli(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.csv.gz"
            self.dev.to_csv(path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                inf.main(["--input", str(path), "--out", tmp, "--split", "dev", "--reps", "50"])
            report = json.loads((Path(tmp) / "dev_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["keys"], 400)
            self.assertEqual(len(report["input_sha256"]), 64)
            self.assertEqual(len(list(Path(tmp).glob("dev_*.csv"))), 5)


if __name__ == "__main__":
    unittest.main()
