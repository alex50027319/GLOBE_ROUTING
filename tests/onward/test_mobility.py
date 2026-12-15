"""Independent unit tests for implementations.onward.mobility.make_trace."""

from __future__ import annotations

import hashlib
import random
import time
import unittest
from collections import deque

import numpy as np

from implementations.onward.mobility import (
    COMM_RADIUS,
    DOMAIN_BOUNDS,
    DT,
    NUM_NODES,
    NUM_STEPS,
    T0_INDEX,
    make_trace,
)


def _hex_key(tag: str, idx: int) -> str:
    return hashlib.sha256(f"test-mobility-v1|{tag}|{idx}".encode("ascii")).hexdigest()[:32]


def _let_seconds(dp: np.ndarray, dv: np.ndarray, radius: float = COMM_RADIUS) -> float:
    """Constant-velocity link expiration time in seconds (0 if outside radius)."""
    c = float(np.dot(dp, dp)) - radius * radius
    if c >= 0.0:
        return 0.0
    a = float(np.dot(dv, dv))
    if a <= 1e-12:
        return 60.0
    b = float(np.dot(dp, dv))
    disc = max(b * b - a * c, 0.0)
    return min(60.0, max(0.0, (np.sqrt(disc) - b) / a))


def _shortest_path_hops(adj: np.ndarray, src: int, dst: int) -> int:
    if src == dst:
        return 0
    q = deque([(src, 0)])
    seen = {src}
    while q:
        u, dist = q.popleft()
        for v in np.flatnonzero(adj[u]):
            v_int = int(v)
            if v_int == dst:
                return dist + 1
            if v_int not in seen:
                seen.add(v_int)
                q.append((v_int, dist + 1))
    return -1


class TestMobilityContract(unittest.TestCase):
    """Contract, bounds, kinematics, validation, determinism, and RNG isolation."""

    def test_validation_errors(self) -> None:
        valid = _hex_key("val", 0)
        for bad_key in ("", "abc", "z" * 32, valid + "0", valid[:-1], 12345):
            with self.assertRaises(ValueError):
                make_trace(bad_key, "ordinary", "A", 10.0)  # type: ignore[arg-type]
        for bad_pop in ("normal", "ORDINARY", "", None):
            with self.assertRaises(ValueError):
                make_trace(valid, bad_pop, "A", 10.0)  # type: ignore[arg-type]
        for bad_gen in ("C", "a", "", None):
            with self.assertRaises(ValueError):
                make_trace(valid, "ordinary", bad_gen, 10.0)  # type: ignore[arg-type]
        for bad_spd in (0.0, -5.0, float("nan"), float("inf"), True, "10"):
            with self.assertRaises(ValueError):
                make_trace(valid, "ordinary", "A", bad_spd)  # type: ignore[arg-type]

    def test_shape_dtype_bounds_speed_and_kinematics_all_regimes(self) -> None:
        for pop in ("ordinary", "bottleneck"):
            for gen in ("A", "B"):
                for spd in (10.0, 30.0):
                    mean_speeds = []
                    for i in range(12):
                        key = _hex_key(f"{pop}_{gen}_{spd}", i)
                        pos, vel, src, dst = make_trace(key, pop, gen, spd)

                        self.assertIsInstance(pos, np.ndarray)
                        self.assertIsInstance(vel, np.ndarray)
                        self.assertEqual(pos.shape, (NUM_STEPS, NUM_NODES, 3))
                        self.assertEqual(vel.shape, (NUM_STEPS, NUM_NODES, 3))
                        self.assertEqual(pos.dtype, np.float64)
                        self.assertEqual(vel.dtype, np.float64)
                        self.assertTrue(np.all(np.isfinite(pos)))
                        self.assertTrue(np.all(np.isfinite(vel)))

                        self.assertIs(type(src), int)
                        self.assertIs(type(dst), int)
                        self.assertTrue(0 <= src < NUM_NODES)
                        self.assertTrue(0 <= dst < NUM_NODES)
                        self.assertNotEqual(src, dst)

                        # Domain bounds: [0, 480] x [0, 480] x [0, 80]
                        self.assertTrue(np.all(pos >= 0.0))
                        self.assertTrue(np.all(pos <= DOMAIN_BOUNDS[None, None, :]))

                        # Speed bounds and step displacement consistency
                        v_norm = np.linalg.norm(vel, axis=-1)
                        self.assertTrue(np.all(v_norm > 0.0))
                        self.assertLessEqual(float(v_norm.max()), spd + 1e-8)
                        mean_speeds.append(float(v_norm.mean()))

                        dp = np.diff(pos, axis=0)
                        step_speed = np.linalg.norm(dp, axis=-1) / DT
                        self.assertLessEqual(float(step_speed.max()), spd + 1e-6)

                        # On almost all intervals (no bounce/waypoint turn), pos[k+1]-pos[k] == vel[k]*DT
                        err = np.linalg.norm(dp - vel[:-1] * DT, axis=-1)
                        exact_frac = float(np.mean(err < 1e-6))
                        self.assertGreater(
                            exact_frac,
                            0.90,
                            f"Kinematic mismatch in {pop}/{gen} v={spd}: exact_frac={exact_frac:.3f}",
                        )

                    # Mean speed must scale proportionally with speed_mps
                    if spd == 10.0:
                        self._mean_v10 = float(np.mean(mean_speeds))
                    else:
                        ratio = float(np.mean(mean_speeds)) / self._mean_v10
                        self.assertTrue(
                            2.7 < ratio < 3.3,
                            f"Speed scaling anomaly in {pop}/{gen}: ratio={ratio:.3f}",
                        )

    def test_reproducibility_and_case_normalization(self) -> None:
        key_lo = _hex_key("repro", 7)
        key_hi = key_lo.upper()
        for pop in ("ordinary", "bottleneck"):
            for gen in ("A", "B"):
                p1, v1, s1, d1 = make_trace(key_lo, pop, gen, 10)
                p2, v2, s2, d2 = make_trace(key_hi, pop, gen, 10.0)
                self.assertTrue(np.array_equal(p1, p2))
                self.assertTrue(np.array_equal(v1, v2))
                self.assertEqual((s1, d1), (s2, d2))

    def test_local_rng_isolation(self) -> None:
        key = _hex_key("rng_iso", 3)
        np.random.seed(12345)
        random.seed(12345)
        np_state_before = np.random.get_state()
        py_state_before = random.getstate()

        ref = make_trace(key, "bottleneck", "B", 30.0)

        np_state_after = np.random.get_state()
        py_state_after = random.getstate()
        self.assertEqual(np_state_before[0], np_state_after[0])
        self.assertTrue(np.array_equal(np_state_before[1], np_state_after[1]))
        self.assertEqual(np_state_before[2:], np_state_after[2:])
        self.assertEqual(py_state_before, py_state_after)

        # Mutating global RNGs must not alter make_trace output
        np.random.seed(99999)
        random.seed(99999)
        _ = np.random.random(100)
        _ = random.random()
        again = make_trace(key, "bottleneck", "B", 30.0)
        self.assertTrue(np.array_equal(ref[0], again[0]))
        self.assertTrue(np.array_equal(ref[1], again[1]))
        self.assertEqual((ref[2], ref[3]), (again[2], again[3]))

    def test_key_independence_and_non_rotation(self) -> None:
        """Different keys must yield distinct pairwise distance matrices (not mere rotations)."""
        for pop in ("ordinary", "bottleneck"):
            for gen in ("A", "B"):
                sigs = []
                endpoints = set()
                for i in range(40):
                    p, _, s, d = make_trace(_hex_key(f"indep_{pop}_{gen}", i), pop, gen, 30.0)
                    p0 = p[T0_INDEX]
                    dmat = np.linalg.norm(p0[:, None, :] - p0[None, :, :], axis=-1)
                    tri = np.sort(dmat[np.triu_indices(NUM_NODES, 1)])
                    sigs.append(tuple(np.round(tri[:16], 2)))
                    endpoints.add((s, d))
                # Zero duplicate distance signatures across 40 independent keys
                self.assertEqual(len(set(sigs)), 40, f"Duplicate geometry in {pop}/{gen}")
                # Endpoints are genuinely permuted/randomized (not fixed node IDs)
                self.assertGreater(len(endpoints), 30, f"Endpoint bias in {pop}/{gen}")


class TestMobilityFourFamilies(unittest.TestCase):
    """Statistical separation, anti-filtering, anti-bias, and throughput checks."""

    @staticmethod
    def _collect_family_stats(pop: str, gen: str, speed: float, n_keys: int = 120) -> dict[str, float]:
        connected = 0
        hops = []
        degrees = []
        vel_align = []
        dead1_hits = 0
        deg2_let_pair_hits = 0
        greedy_trap_hits = 0
        greedy_total = 0
        src_counts = np.zeros(NUM_NODES, dtype=np.int64)
        dst_counts = np.zeros(NUM_NODES, dtype=np.int64)

        for i in range(n_keys):
            p, v, s, d = make_trace(_hex_key(f"stat_{pop}_{gen}_{speed}", i), pop, gen, speed)
            src_counts[s] += 1
            dst_counts[d] += 1
            p0, v0 = p[T0_INDEX], v[T0_INDEX]
            dmat = np.linalg.norm(p0[:, None, :] - p0[None, :, :], axis=-1)
            adj = (dmat <= COMM_RADIUS) & (~np.eye(NUM_NODES, dtype=bool))
            degrees.append(float(adj.sum() / NUM_NODES))

            h = _shortest_path_hops(adj, s, d)
            if h > 0:
                connected += 1
                hops.append(h)

            ii, jj = np.where(np.triu(adj, 1))
            if len(ii) > 0:
                vn = v0 / np.maximum(np.linalg.norm(v0, axis=-1, keepdims=True), 1e-9)
                vel_align.append(float(np.mean(np.sum(vn[ii] * vn[jj], axis=-1))))

            d_sd = float(np.linalg.norm(p0[s] - p0[d]))
            fwd = [
                int(u)
                for u in np.flatnonzero(adj[s])
                if int(u) != d and float(np.linalg.norm(p0[u] - p0[d])) < d_sd
            ]
            if fwd:
                best_u = min(fwd, key=lambda u: float(np.linalg.norm(p0[u] - p0[d])))
                has_dead = False
                has_short = False
                has_long = False
                best_trap = False
                for u in fwd:
                    unbrs = [int(w) for w in np.flatnonzero(adj[u]) if int(w) != s]
                    if not unbrs:
                        has_dead = True
                        if u == best_u:
                            best_trap = True
                    else:
                        ml = max(_let_seconds(p0[w] - p0[u], v0[w] - v0[u]) for w in unbrs)
                        if ml < 0.30:
                            has_short = True
                            if u == best_u:
                                best_trap = True
                        elif ml >= 0.55:
                            has_long = True
                dead1_hits += int(has_dead)
                deg2_let_pair_hits += int(has_short and has_long)
                greedy_total += 1
                greedy_trap_hits += int(best_trap)

        return {
            "conn": connected / n_keys,
            "mean_hop": float(np.mean(hops)) if hops else 0.0,
            "mean_deg": float(np.mean(degrees)),
            "vel_align": float(np.mean(vel_align)) if vel_align else 0.0,
            "dead1_rate": dead1_hits / n_keys,
            "deg2_let_pair_rate": deg2_let_pair_hits / n_keys,
            "greedy_trap_rate": greedy_trap_hits / max(greedy_total, 1),
            "unique_src": float(np.count_nonzero(src_counts)),
            "unique_dst": float(np.count_nonzero(dst_counts)),
        }

    def test_four_families_distinct_and_unfiltered(self) -> None:
        oa = self._collect_family_stats("ordinary", "A", 30.0, n_keys=120)
        ob = self._collect_family_stats("ordinary", "B", 30.0, n_keys=120)
        ba = self._collect_family_stats("bottleneck", "A", 30.0, n_keys=120)
        bb = self._collect_family_stats("bottleneck", "B", 30.0, n_keys=120)

        # 1. Ordinary A (3D RWP) vs Ordinary B (cluster mobility):
        #    B has much higher neighbor velocity alignment & denser local clusters.
        self.assertGreater(ob["vel_align"], oa["vel_align"] + 0.20)
        self.assertGreater(ob["mean_deg"], oa["mean_deg"] + 2.5)

        # 2. Ordinary vs Bottleneck:
        #    Bottleneck has longer multi-hop paths and higher onward-trap prevalence.
        self.assertGreater(ba["mean_hop"], oa["mean_hop"] + 0.8)
        self.assertGreater(bb["mean_hop"], oa["mean_hop"] + 0.6)
        self.assertGreater(ba["dead1_rate"], oa["dead1_rate"] + 0.08)

        # 3. Bottleneck A (structural dead-end) vs Bottleneck B (time-varying mobile LET):
        #    A has more immediate dead-ends; B has more deg>=2 short-vs-long LET pairs.
        self.assertGreater(ba["dead1_rate"], bb["dead1_rate"] + 0.05)
        self.assertGreater(bb["deg2_let_pair_rate"], ba["deg2_let_pair_rate"] + 0.05)

        # 4. No forced connectivity filtering: disconnections naturally occur (< 1.0)
        for name, st in (("ord/A", oa), ("ord/B", ob), ("bot/A", ba), ("bot/B", bb)):
            self.assertLess(st["conn"], 1.0, f"{name} appears artificially filtered for 100% connectivity")
            self.assertGreater(st["conn"], 0.45, f"{name} connectivity unexpectedly collapsed")
            self.assertGreaterEqual(st["unique_src"], 20, f"{name} source ID distribution skewed")
            self.assertGreaterEqual(st["unique_dst"], 20, f"{name} destination ID distribution skewed")

        # 5. No candidate-dominance cheat: greedy best neighbor is neither 0% nor 100% trap
        for name, st in (("bot/A", ba), ("bot/B", bb)):
            self.assertGreater(st["greedy_trap_rate"], 0.05, f"{name} trap rate too low")
            self.assertLess(st["greedy_trap_rate"], 0.80, f"{name} trap rate suspiciously deterministic")

    def test_throughput_budget(self) -> None:
        """Generating 100 traces across all 4 families should stay well under 1.0 s total."""
        t0 = time.perf_counter()
        regimes = (("ordinary", "A"), ("ordinary", "B"), ("bottleneck", "A"), ("bottleneck", "B"))
        for i in range(100):
            pop, gen = regimes[i & 3]
            spd = 10.0 if (i & 4) == 0 else 30.0
            make_trace(_hex_key("perf", i), pop, gen, spd)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0, f"100 traces took {elapsed:.3f}s (> 1.0s budget)")


if __name__ == "__main__":
    unittest.main()
