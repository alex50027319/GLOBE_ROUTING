"""Independent tests for implementations.onward.policy.

Run from the repository root::

    python -B -m unittest tests.onward.test_policy -v

The original review/Onward_Study codec and the Phase11 coefficient CSV are used
only as optional test oracles (skipped when absent); policy.py never imports
them.
"""
from __future__ import annotations

import csv
import importlib.util
import itertools
import math
import random
import sys
import unittest
from math import comb
from pathlib import Path

import numpy as np

from implementations.onward import policy as P
from implementations.onward.policy import KINDS, PHASE11_SEED42, TOP2_LEVELS, advertise, decode_bit, score

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "review" / "Onward_Study"
CSV42 = (
    ROOT
    / "deliverables/predictive_prior_causal_ablation_20260907/extracted/seed_42"
    / "learned_parameters_and_test_agreement.csv"
)
SPEC_BYTES = {"local": 0, "set1": 1, "two": 1, "degree": 1, "set2": 2, "top2": 4, "set1fixed": 1}
T, TAU = 0.5, 0.05


def load_original():
    """Load review/Onward_Study exit_code.py and beacon_byte.py as test oracles."""
    paths = {"exit_code": STUDY / "exit_code.py", "beacon_byte": STUDY / "beacon_byte.py"}
    if not all(p.exists() for p in paths.values()):
        return None
    saved = {name: sys.modules.get(name) for name in paths}
    write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never write into the review folder
    try:
        mods = {}
        for name, path in paths.items():
            spec = importlib.util.spec_from_file_location(name, path)
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]  # beacon_byte imports exit_code by name
            spec.loader.exec_module(mods[name])
        return mods["exit_code"], mods["beacon_byte"]
    finally:
        sys.dont_write_bytecode = write
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


ORIGINAL = load_original()


def formula_code(n, v, stable, r):
    """Independent size-then-colex numbering (exit_code.encode formula)."""
    s = sorted(stable)
    if len(s) > r:  # overflow = last symbol = symbols(n, r) - 1
        return sum(comb(n - 1, j) for j in range(r + 1))
    return sum(comb(n - 1, j) for j in range(len(s))) + sum(
        comb(x - (x > v), j) for j, x in enumerate(s, 1)
    )


def has_exit(table, tau, excluded, age=0.0):
    return any(t >= tau + age for w, t in table.items() if w not in excluded)


def random_table(rng, n, v, pool=(0.0, 0.01, 0.049, 0.05, 0.051, 0.1, 0.3, 0.55, 1.05, 2.0, 60.0)):
    others = [w for w in range(n) if w != v]
    k = rng.randint(0, min(len(others), 8))
    return {w: (rng.choice(pool) if rng.random() < 0.5 else rng.uniform(0, 3)) for w in rng.sample(others, k)}


class LayoutAndValidation(unittest.TestCase):
    def test_kinds_and_lengths(self):
        self.assertEqual(set(KINDS), set(SPEC_BYTES))
        rng = random.Random(1)
        for n in (3, 24, 32):
            for _ in range(200):
                v = rng.randrange(n)
                table = random_table(rng, n, v)
                for kind, size in SPEC_BYTES.items():
                    self.assertEqual(len(advertise(kind, n, v, table, TAU, T)), size, kind)

    def test_local_is_always_unknown(self):
        self.assertEqual(advertise("local", 24, 0, {1: 2.0}, TAU, T), b"")
        for payload in (b"", b"\x01"):
            self.assertIsNone(decode_bit("local", 24, 0, payload, 1, None, frozenset(), 0.0, TAU, T))

    def test_order_independent_and_deterministic(self):
        rng = random.Random(2)
        for _ in range(300):
            v = rng.randrange(24)
            table = random_table(rng, 24, v, pool=(0.3, 0.3, 1.0, 1.0, 0.05))
            items = list(table.items())
            rng.shuffle(items)
            for kind in KINDS:
                self.assertEqual(advertise(kind, 24, v, table, TAU, T), advertise(kind, 24, v, dict(items), TAU, T))

    def test_numpy_scalars_and_boundaries_accepted(self):
        msg = advertise("set1", 24, np.int64(0), {np.int64(1): np.float32(2.0), 2: 0, 3: 60}, np.float64(TAU), T)
        self.assertEqual(decode_bit("set1", 24, 0, msg, np.int32(1), None, frozenset(), np.float32(0), TAU, T), 1)
        # lifetime == tau is stable (>=); just below is not
        self.assertEqual(advertise("two", 24, 0, {1: TAU, 2: TAU}, TAU, T), b"\x01")
        self.assertEqual(advertise("two", 24, 0, {1: TAU, 2: math.nextafter(TAU, 0)}, TAU, T), b"\x00")

    def test_configuration_errors_raise(self):
        bad = [
            (("set1_R", 24, 0, {}, TAU, T), ValueError),
            ((None, 24, 0, {}, TAU, T), ValueError),
            (("set1", 2, 0, {}, TAU, T), ValueError),
            (("set1", 33, 0, {}, TAU, T), ValueError),
            (("set1", 24.0, 0, {}, TAU, T), TypeError),
            (("set1", 24, 24, {}, TAU, T), ValueError),
            (("set1", 24, -1, {}, TAU, T), ValueError),
            (("set1", 24, 0, {}, 0.0, T), ValueError),
            (("set1", 24, 0, {}, math.nan, T), ValueError),
            (("set1", 24, 0, {}, TAU, -0.5), ValueError),
            (("set1", 24, 0, {}, TAU, math.inf), ValueError),
            (("set1", 24, 0, {0: 1.0}, TAU, T), ValueError),
            (("set1", 24, 0, {24: 1.0}, TAU, T), ValueError),
            (("set1", 24, 0, {1: -1e-9}, TAU, T), ValueError),
            (("set1", 24, 0, {1: 60.000001}, TAU, T), ValueError),
            (("set1", 24, 0, {1: math.nan}, TAU, T), ValueError),
            (("set1", 24, 0, {1: math.inf}, TAU, T), ValueError),
            (("set1", 24, 0, {1: "1"}, TAU, T), TypeError),
            (("set1", 24, 0, {True: 1.0}, TAU, T), TypeError),
            (("set1", 24, 0, [(1, 1.0)], TAU, T), TypeError),
        ]
        for args, error in bad:
            for kind in (args[0],) if args[0] != "set1" else KINDS:
                with self.subTest(args=args, kind=kind), self.assertRaises(error):
                    advertise(kind, *args[1:])

    def test_decode_errors_raise_and_data_errors_are_unknown(self):
        msg = advertise("top2", 24, 0, {1: 2.0}, TAU, T)
        for kwargs, error in [
            (dict(u=0), ValueError),
            (dict(u=24), ValueError),
            (dict(prev=24), ValueError),
            (dict(visited=frozenset({24})), ValueError),
            (dict(visited="ab"), TypeError),
            (dict(payload=[1, 2, 3, 4]), TypeError),
            (dict(age="0"), TypeError),
        ]:
            args = dict(kind="top2", n=24, v=0, payload=msg, u=1, prev=None, visited=frozenset(), age=0.0, tau=TAU, period=T)
            args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                decode_bit(**args)
        for kind in KINDS:
            good = advertise(kind, 24, 0, {1: 2.0, 2: 2.0}, TAU, T)
            for age in (-1e-12, math.nan, math.inf):
                self.assertIsNone(decode_bit(kind, 24, 0, good, 1, None, frozenset(), age, TAU, T))
            for wrong in (b"", good + b"\x00", b"\x00" * 5):
                if len(wrong) != SPEC_BYTES[kind]:
                    self.assertIsNone(decode_bit(kind, 24, 0, wrong, 1, None, frozenset(), 0.0, TAU, T))


class Set1(unittest.TestCase):
    def test_original_examples(self):
        msg = advertise("set1", 24, 0, {1: 2, 2: 0.02}, 1, 0.5)
        self.assertEqual(len(msg), 1)
        self.assertEqual(decode_bit("set1", 24, 0, msg, 1, None, frozenset(), 0, 1, 0.5), 0)
        self.assertEqual(decode_bit("set1", 24, 0, msg, 2, None, frozenset(), 1, 1, 0.5), 1)
        self.assertIsNone(decode_bit("set1", 24, 0, msg, 2, None, frozenset(), 1.001, 1, 0.5))
        empty = advertise("set1", 24, 0, {}, 1, 0.5)
        self.assertEqual(empty, b"\x00")
        self.assertEqual(decode_bit("set1", 24, 0, empty, 2, None, frozenset(), 0.25, 1, 0.5), 0)
        self.assertIsNone(decode_bit("set1", 24, 0, empty, 2, None, frozenset(), 0.251, 1, 0.5))
        for invalid in (b"", b"xx", bytes([63]), bytes([64])):
            self.assertIsNone(decode_bit("set1", 24, 0, invalid, 2, None, frozenset(), 0, 1, 0.5))
        multi = advertise("set1", 32, 3, {0: 3, 31: 1.25}, 1, 0.5)
        self.assertEqual(decode_bit("set1", 32, 3, multi, 31, None, frozenset(), 0.25, 1, 0.5), 1)
        self.assertIsNone(decode_bit("set1", 32, 3, multi, 31, None, frozenset(), 0.251, 1, 0.5))

    def test_exhaustive_single_exclusion(self):
        """30,720 exact age-0 queries (README count) plus soundness of later 1s."""
        total = 0
        for v in range(6):
            ids = [j for j in range(6) if j != v]
            for times in itertools.product((0.99, 1.0, 1.25, 2.5), repeat=5):
                table = dict(zip(ids, times))
                msg = advertise("set1", 6, v, table, 1, 0.5)
                self.assertEqual(msg[0] & 63, formula_code(6, v, [w for w, t in table.items() if t >= 1], 1))
                for u in ids:
                    self.assertEqual(decode_bit("set1", 6, v, msg, u, None, frozenset(), 0, 1, 0.5), has_exit(table, 1, {u}))
                    total += 1
                    for dt in (0.25, 0.5, 1.0):
                        if decode_bit("set1", 6, v, msg, u, None, frozenset(), dt, 1, 0.5) == 1:
                            self.assertTrue(has_exit(table, 1, {u}, dt))
        self.assertEqual(total, 30720)

    def test_prev_and_visited_do_not_change_set1(self):
        msg = advertise("set1", 24, 0, {5: 2.0}, TAU, T)
        for prev, visited in ((None, frozenset()), (5, frozenset({5, 7}))):
            self.assertEqual(decode_bit("set1", 24, 0, msg, 1, prev, visited, 0.0, TAU, T), 1)

    @unittest.skipIf(ORIGINAL is None, "review/Onward_Study codec not present")
    def test_bit_identical_to_original_byte(self):
        _, original = ORIGINAL
        checked = 0
        for v in range(6):
            ids = [j for j in range(6) if j != v]
            for times in itertools.product((0.99, 1.0, 1.25, 2.5), repeat=5):
                table = dict(zip(ids, times))
                msg = advertise("set1", 6, v, table, 1, 0.5)
                self.assertEqual(msg, original.pack(6, v, table, 1, 0.5))
                for u in ids[:3]:
                    for age in (0.0, 0.25, 0.2500001, 0.5, 1.0, 1.0000001):
                        self.assertEqual(
                            decode_bit("set1", 6, v, msg, u, None, frozenset(), age, 1, 0.5),
                            original.read(6, v, msg, [u], age, 0.5)[0],
                        )
                        checked += 1
        rng = random.Random(3)
        for _ in range(3000):
            n = rng.choice((3, 4, 24, 32))
            v = rng.randrange(n)
            table = random_table(rng, n, v)
            msg = advertise("set1", n, v, table, TAU, T)
            self.assertEqual(msg, original.pack(n, v, table, TAU, T))
            u = rng.choice([w for w in range(n) if w != v])
            for payload in (msg, bytes([rng.randrange(256)])):
                age = rng.choice((0.0, 0.1, 0.25, 0.26, 0.5, 0.75, 1.0, 1.2))
                self.assertEqual(
                    decode_bit("set1", n, v, payload, u, None, frozenset(), age, TAU, T),
                    original.read(n, v, payload, [u], age, T)[0],
                )
                checked += 1
        self.assertGreater(checked, 40000)


class Set1FixedTwoDegree(unittest.TestCase):
    def test_set1fixed_is_set1_code_with_fixed_expiry(self):
        rng = random.Random(4)
        for _ in range(2000):
            n = rng.choice((3, 24, 32))
            v = rng.randrange(n)
            table = random_table(rng, n, v)
            fixed = advertise("set1fixed", n, v, table, TAU, T)
            self.assertEqual(fixed[0], advertise("set1", n, v, table, TAU, T)[0] & 63)
            u = rng.choice([w for w in range(n) if w != v])
            truth = has_exit(table, TAU, {u})
            self.assertEqual(decode_bit("set1fixed", n, v, fixed, u, None, frozenset(), 0.0, TAU, T), truth)
            self.assertEqual(decode_bit("set1fixed", n, v, fixed, u, None, frozenset(), T, TAU, T), truth)
            self.assertIsNone(decode_bit("set1fixed", n, v, fixed, u, None, frozenset(), math.nextafter(T, 1), TAU, T))
            self.assertIsNone(decode_bit("set1fixed", n, v, bytes([fixed[0] | 64]), u, None, frozenset(), 0.0, TAU, T))
        # the empty code also lives a full T here, not 0.5 T
        self.assertEqual(decode_bit("set1fixed", 24, 0, b"\x00", 1, None, frozenset(), 0.4, TAU, T), 0)
        self.assertIsNone(decode_bit("set1", 24, 0, b"\x00", 1, None, frozenset(), 0.4, TAU, T))

    def test_two_and_degree(self):
        rng = random.Random(5)
        for _ in range(2000):
            n = rng.choice((3, 24, 32))
            v = rng.randrange(n)
            table = random_table(rng, n, v)
            two = advertise("two", n, v, table, TAU, T)
            degree = advertise("degree", n, v, table, TAU, T)
            self.assertEqual(two[0], int(sum(t >= TAU for t in table.values()) >= 2))
            self.assertEqual(degree[0], int(len(table) >= 2))
            for u in [w for w in range(n) if w != v][:4]:  # receiver independent
                for kind, msg in (("two", two), ("degree", degree)):
                    self.assertEqual(decode_bit(kind, n, v, msg, u, None, frozenset(), T, TAU, T), msg[0])
                    self.assertIsNone(decode_bit(kind, n, v, msg, u, None, frozenset(), T + 1e-9, TAU, T))
        self.assertEqual(advertise("degree", 24, 0, {1: 0.0, 2: 0.0}, TAU, T), b"\x01")
        self.assertEqual(advertise("two", 24, 0, {1: 0.0, 2: 0.0}, TAU, T), b"\x00")
        for kind in ("two", "degree"):
            for value in (2, 128, 255):
                self.assertIsNone(decode_bit(kind, 24, 0, bytes([value]), 1, None, frozenset(), 0.0, TAU, T))


class Set2(unittest.TestCase):
    def test_symbol_counts_and_numbering(self):
        for n, symbols in ((24, 278), (32, 498)):
            sets, index, overflow = P._codebook(n, 5, 2)
            self.assertEqual(overflow + 1, symbols)
            self.assertLess(overflow, 512)  # fits the 9-bit field
        sets, index, overflow = P._codebook(3, 1, 2)
        self.assertIsNone(overflow)  # n=3: |S| <= 2 always, no overflow symbol
        self.assertEqual(len(sets), 4)
        for n in (3, 4, 6, 24, 32):
            for v in {0, n // 2, n - 1}:
                others = [w for w in range(n) if w != v]
                for size in (0, 1, 2):
                    for s in itertools.islice(itertools.combinations(others, size), 400):
                        self.assertEqual(P._encode(n, v, list(s), 2), formula_code(n, v, s, 2))
                        self.assertEqual(P._codebook(n, v, 2)[0][formula_code(n, v, s, 2)], frozenset(s))

    def test_exact_two_exclusion_and_soundness(self):
        checked = 0
        for n, vs in ((5, range(5)), (6, (0, 3, 5))):
            for v in vs:
                ids = [j for j in range(n) if j != v]
                for times in itertools.product((0.99, 1.0, 1.25, 2.5), repeat=n - 1):
                    table = dict(zip(ids, times))
                    msg = advertise("set2", n, v, table, 1, 0.5)
                    self.assertEqual(int.from_bytes(msg, "big") & 0x1FF,
                                     formula_code(n, v, [w for w, t in table.items() if t >= 1], 2))
                    for u in ids:
                        for prev in [None, v] + [w for w in ids if w != u]:
                            e = {u} if prev is None else {u, prev}
                            bit = decode_bit("set2", n, v, msg, u, prev, frozenset(), 0, 1, 0.5)
                            self.assertEqual(bit, has_exit(table, 1, e))
                            checked += 1
                            for dt in (0.25, 1.0):
                                if decode_bit("set2", n, v, msg, u, prev, frozenset(), dt, 1, 0.5) == 1:
                                    self.assertTrue(has_exit(table, 1, e, dt))
        self.assertGreater(checked, 100000)

    def test_invalid_set2_payloads(self):
        n, v = 24, 0
        for word in (0x4000, (1 << 9) | 3, 278, 511, 0xC000 | 277 | (1 << 13)):
            self.assertIsNone(decode_bit("set2", n, v, word.to_bytes(2, "big"), 1, None, frozenset(), 0.0, TAU, T))
        self.assertEqual(decode_bit("set2", n, v, (277).to_bytes(2, "big"), 1, 2, frozenset(), 0.0, TAU, T), 1)
        self.assertIsNone(decode_bit("set2", 3, 0, (4).to_bytes(2, "big"), 1, None, frozenset(), 0.0, TAU, T))

    @unittest.skipIf(ORIGINAL is None, "review/Onward_Study codec not present")
    def test_matches_original_exit_code(self):
        exit_code, _ = ORIGINAL
        for n in range(4, 10):
            v = n // 2
            ids = [i for i in range(n) if i != v]
            for size in range(0, 4):
                for s in itertools.combinations(ids, size):
                    code = exit_code.encode(n, v, s, 2)
                    table = {w: 2.0 for w in s}
                    word = int.from_bytes(advertise("set2", n, v, table, 1, 0.5), "big")
                    self.assertEqual(word & 0x1FF, code)
                    for u, prev in itertools.permutations(ids, 2):
                        self.assertEqual(
                            decode_bit("set2", n, v, word.to_bytes(2, "big"), u, prev, frozenset(), 0, 1, 0.5),
                            int(exit_code.decision(n, v, code, 2, {u, prev})),
                        )


class Top2(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(len(TOP2_LEVELS), 256)
        self.assertEqual((TOP2_LEVELS[0], TOP2_LEVELS[1], TOP2_LEVELS[255]), (0.0, 0.005, 60.0))
        self.assertTrue(all(a < b for a, b in zip(TOP2_LEVELS, TOP2_LEVELS[1:])))
        self.assertLess(max(b / a for a, b in zip(TOP2_LEVELS[1:], TOP2_LEVELS[2:])), 1.038)

    def test_layout(self):
        table = {7: 2.0, 3: 0.3, 9: 0.3, 4: 0.01}
        word = int.from_bytes(advertise("top2", 24, 0, table, TAU, T), "big")
        e1 = max(i for i, x in enumerate(TOP2_LEVELS) if x <= 2.0 - TAU)
        e2 = max(i for i, x in enumerate(TOP2_LEVELS) if x <= 0.3 - TAU)
        self.assertEqual(word, (3 << 30) | (7 << 25) | (3 << 20) | (e1 << 12) | (e2 << 4))
        self.assertEqual(advertise("top2", 24, 0, {4: 0.01}, TAU, T), b"\x00\x00\x00\x00")

    def test_exact_at_age_zero_and_sound_later(self):
        rng = random.Random(6)
        unknown = 0
        for _ in range(6000):
            n = rng.choice((3, 6, 24, 32))
            v = rng.randrange(n)
            table = random_table(rng, n, v)
            msg = advertise("top2", n, v, table, TAU, T)
            others = [w for w in range(n) if w != v]
            u = rng.choice(others)
            prev = rng.choice([None, v] + others)
            visited = frozenset(rng.sample(range(n), rng.randint(0, min(n, 6))))
            e = set(visited) | {u} | ({prev} if prev is not None else set())
            stable = sorted((w for w, t in table.items() if t >= TAU), key=lambda w: (-table[w], w))
            bit = decode_bit("top2", n, v, msg, u, prev, visited, 0.0, TAU, T)
            if len(stable) >= 3 and set(stable[:2]) <= e:
                self.assertIsNone(bit)
                unknown += 1
            else:
                self.assertEqual(bit, has_exit(table, TAU, e))
            for age in (0.01, 0.1, 0.25, 0.3, 1.0):
                bit = decode_bit("top2", n, v, msg, u, prev, visited, age, TAU, T)
                if bit == 1:
                    self.assertTrue(has_exit(table, TAU, e, age))
                elif bit == 0:  # wrong only inside one quantization step
                    self.assertLessEqual(age, 0.5 * T)
                    for w, t in table.items():
                        if w not in e and t >= TAU:
                            self.assertLess(t - TAU, max(0.005, age * 1.0378))
        self.assertGreater(unknown, 0)

    def test_u_and_prev_are_always_excluded(self):
        msg = advertise("top2", 24, 0, {1: 2.0, 2: 1.0}, TAU, T)
        self.assertEqual(decode_bit("top2", 24, 0, msg, 1, None, frozenset(), 0.0, TAU, T), 1)
        self.assertEqual(decode_bit("top2", 24, 0, msg, 1, 2, frozenset(), 0.0, TAU, T), 0)
        self.assertEqual(decode_bit("top2", 24, 0, msg, 3, None, frozenset({1, 2}), 0.0, TAU, T), 0)
        self.assertIsNone(decode_bit("top2", 24, 0, msg, 1, 2, frozenset(), 0.26, TAU, T))

    def test_corrupted_payloads_are_unknown(self):
        good = int.from_bytes(advertise("top2", 24, 0, {1: 2.0, 2: 1.0}, TAU, T), "big")
        words = [
            good | 1,  # reserved bits
            (good & ~(31 << 25)) | (24 << 25),  # id outside roster
            good & ~(31 << 25),  # id == v (0)
            (good & ~(31 << 20)) | (1 << 20),  # duplicate ids
            (good & ~(255 << 12)),  # e1 < e2
            (1 << 30) | (1 << 25) | (2 << 20),  # unused slot not zero
            (0 << 30) | (1 << 25),  # c = 0 with data
        ]
        for word in words:
            self.assertIsNone(decode_bit("top2", 24, 0, word.to_bytes(4, "big"), 3, None, frozenset(), 0.0, TAU, T), hex(word))


def old_choose_scores(progress, x, onward):
    """float32 core of review/DiSwitch_20261214/probe.py choose() with the
    forwardability terms omitted; x columns = margin, life, queue (0), onward."""
    keys = ("geographic_strength", "forwardability_binary_strength", "forwardability_count_strength",
            "margin_strength", "lifetime_strength", "queue_headroom_strength",
            "onward_lifetime_strength", "break_penalty", "predictive_weight")
    w = np.array([PHASE11_SEED42[k] for k in keys], np.float32)
    s = w[0] * progress
    active = np.array([True, True, True, onward])
    s = s + w[8] * np.sum(x * w[3:7] * active, axis=1)
    deficit = np.maximum(np.array([0.04, 0.2, 0, 0.2], np.float32) - x, 0)
    return s - w[8] * w[7] * np.sum(deficit * active, axis=1)


class Score(unittest.TestCase):
    G, M, L, O, B = (PHASE11_SEED42[k] for k in (
        "geographic_strength", "margin_strength", "lifetime_strength", "onward_lifetime_strength", "break_penalty"))

    @unittest.skipIf(not CSV42.exists(), "Phase11 seed 42 CSV not present")
    def test_constants_are_verbatim_csv(self):
        with CSV42.open(encoding="utf8") as f:
            row = next(r for r in csv.DictReader(f) if r["method"] == "Existing Phase11 Predictive Prior")
        self.assertEqual(row["training_seed"], "42")
        for key, value in PHASE11_SEED42.items():
            self.assertEqual(float(row[key]), value, key)

    def test_constants_are_float32_values(self):
        for key, value in PHASE11_SEED42.items():
            self.assertEqual(float(np.float32(value)), value, key)

    def test_formula_and_neutral_bit(self):
        rng = random.Random(7)
        for _ in range(5000):
            p, m, l = rng.uniform(-0.35, 0.35), rng.choice((0, 0.04, 1, rng.random())), rng.choice((0, 0.2, 1, rng.random()))
            dm, dl = max(0.04 - m, 0.0), max(0.2 - l, 0.0)
            z0 = self.G * p + 1.0 * (self.M * m + self.L * l) - 1.0 * self.B * (dm + dl)
            self.assertEqual(score(p, m, l, None), z0)
            for b in (0, 1):
                z = self.G * p + 1.0 * (self.M * m + self.L * l + self.O * b) - 1.0 * self.B * (dm + dl + max(0.2 - b, 0.0))
                self.assertEqual(score(p, m, l, b), z)
            self.assertAlmostEqual(score(p, m, l, 1) - score(p, m, l, None), self.O, places=12)
            self.assertAlmostEqual(score(p, m, l, None) - score(p, m, l, 0), 0.2 * self.B, places=12)
            self.assertGreater(score(p, m, l, 1), score(p, m, l, None))
            self.assertGreater(score(p, m, l, None), score(p, m, l, 0))
            rounded = 10.326 * p + 0.096 * m + 0.178 * l - 8.890 * (dm + dl)
            self.assertLess(abs(score(p, m, l, None) - rounded), 1e-3)  # README rounding

    def test_equivalent_to_old_float32_choose(self):
        rng = np.random.default_rng(8)
        compared = 0
        for _ in range(3000):
            k = int(rng.integers(2, 9))
            progress = rng.uniform(-0.3, 0.3, k).astype(np.float32)
            x = np.zeros((k, 4), np.float32)
            x[:, 0] = rng.choice([0, 0.04, 1, *rng.random(3)], k)
            x[:, 1] = rng.choice([0, 0.2, 1, *rng.random(3)], k)
            x[:, 3] = rng.integers(0, 2, k)
            for onward in (True, False):
                old = old_choose_scores(progress, x, onward)
                new = np.array([score(float(p), float(r[0]), float(r[1]), int(r[3]) if onward else None)
                                for p, r in zip(progress, x)])
                np.testing.assert_allclose(new, old, rtol=1e-5, atol=1e-5)
                top = np.sort(new)
                if top[-1] - top[-2] > 1e-4:
                    self.assertEqual(int(np.argmax(new)), int(np.argmax(old)))
                    compared += 1
        self.assertGreater(compared, 5000)

    def test_boundaries_and_monotonicity(self):
        p = 0.1
        self.assertEqual(score(p, 0.04, 1.0, None), self.G * p + (self.M * 0.04 + self.L * 1.0))
        self.assertEqual(score(p, 1.0, 0.2, None), self.G * p + (self.M * 1.0 + self.L * 0.2))
        self.assertLess(score(p, 0.04 - 1e-9, 1.0, None), score(p, 0.04, 1.0, None))
        self.assertLess(score(p, 1.0, 0.2 - 1e-9, None), score(p, 1.0, 0.2, None))
        self.assertAlmostEqual(score(p, 0.04 - 1e-6, 1.0, None) - score(p, 0.04, 1.0, None),
                               -1e-6 * (self.M + self.B), places=12)
        for m, l in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)):
            self.assertTrue(math.isfinite(score(0.0, m, l, 0)))
        self.assertEqual(score(0.0, 0.0, 0.0, 0), -self.B * (0.04 + 0.2 + 0.2))
        grid = np.linspace(0, 1, 101)
        for bit in (None, 0, 1):
            self.assertTrue(np.all(np.diff([score(0.0, m, 0.5, bit) for m in grid]) > 0))
            self.assertTrue(np.all(np.diff([score(0.0, 0.5, l, bit) for l in grid]) > 0))
            self.assertTrue(np.all(np.diff([score(q, 0.5, 0.5, bit) for q in np.linspace(-1, 1, 101)]) > 0))

    def test_input_types_and_errors(self):
        self.assertEqual(score(0.1, 0.5, 0.5, True), score(0.1, 0.5, 0.5, 1))
        self.assertEqual(score(np.float32(0.25), np.float64(0.5), 0.5, np.int64(0)), score(0.25, 0.5, 0.5, 0))
        for args, error in [
            ((math.nan, 0.5, 0.5, None), ValueError),
            ((math.inf, 0.5, 0.5, None), ValueError),
            ((0.1, -1e-12, 0.5, None), ValueError),
            ((0.1, 1 + 1e-12, 0.5, None), ValueError),
            ((0.1, 0.5, math.nan, None), ValueError),
            ((0.1, 0.5, 1.5, None), ValueError),
            ((0.1, 0.5, 0.5, 2), ValueError),
            ((0.1, 0.5, 0.5, -1), ValueError),
            ((0.1, 0.5, 0.5, 0.5), TypeError),
            ((0.1, 0.5, 0.5, "1"), TypeError),
            (("0.1", 0.5, 0.5, None), TypeError),
            ((True, 0.5, 0.5, None), TypeError),
        ]:
            with self.subTest(args=args), self.assertRaises(error):
                score(*args)


if __name__ == "__main__":
    unittest.main()
