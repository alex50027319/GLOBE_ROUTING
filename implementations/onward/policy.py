"""Onward beacon codes and the frozen Phase11 local score (Onward pilot, plan 2).

Public contract used by the coordinator::

    advertise(kind, n, v, lifetimes, tau, period) -> bytes
    decode_bit(kind, n, v, payload, u, prev, visited, age, tau, period) -> int | None
    score(progress, margin, life, bit) -> float

Times are seconds.  ``lifetimes`` maps each confirmed neighbor ``w`` of the
advertiser ``v`` to its predicted residual link lifetime (0..60 s) at beacon
generation.  ``w`` is *stable* when its lifetime is >= ``tau``.  The receiver
``u`` asks one question about the candidate ``v``: does ``v`` still keep a stable
neighbor outside an excluded set ``E``, ``B = 1[S_v - E != {}]``, ``age`` seconds
after generation?  ``decode_bit`` answers 1, 0 or None (unknown).

One rule per kind (E is the receiver-side exclusion set):

=========  =====  ==========================================  =====================
kind       bytes  payload                                     decode
=========  =====  ==========================================  =====================
local      0      nothing                                     always None
set1       1      old 1 B spec: [q:2][code:6], r=1 exit code  E={u}; valid while
                                                              age <= T*BINS[q]
                                                              (empty code: 0.5 T)
set1fixed  1      set1 code with q forced to 0                E={u}; valid while
                                                              age <= T
two        1      1 if >= 2 stable neighbors else 0           valid while age <= T
degree     1      1 if >= 2 confirmed neighbors else 0        valid while age <= T
set2       2      [q:2][00000][code:9], r=2 exit code         E={u, prev}; set1
                                                              validity rule
top2       4      [c:2][id1:5][id2:5][e1:8][e2:8][0000]       E=visited+{u, prev};
                                                              see _read_top2
=========  =====  ==========================================  =====================

* Exit code (r = 1 or 2): symbol 0 is the empty set, then every stable set of
  size <= r ranked by size and then colex order over the roster without ``v``,
  then one overflow symbol for ``|S| > r`` (absent when ``n - 1 <= r``).  This
  is the numbering of review/Onward_Study/exit_code.py.  With ``|E| <= r`` the
  answer is exact, including overflow (answer 1).
* q (set1, set2) is the longest bin of ``BINS = (0, .5, 1, 2)`` periods with
  ``bound >= tau + T*BINS[q]``.  ``bound`` is the lifetime of the weakest
  member that the claim needs: the smallest stable lifetime when ``|S| <= r``,
  otherwise the (r+1)-th longest one.  q is 0 for the empty set.
* top2 lists the ``k = min(c, 2)`` longest stable neighbors (ties by lower ID),
  ``c = min(|S|, 3)`` (3 means "three or more").  ``e`` is the excess lifetime
  ``t - tau`` floor-quantized on TOP2_LEVELS (0, then 5 ms .. 60 s log grid).
* Data-plane problems (wrong length, unassigned symbol, reserved bits set,
  negative or non-finite age, expiry) give None.  Programming errors (unknown
  kind, n outside 3..32, IDs outside the roster, u == v, non-positive tau or
  period, lifetimes outside 0..60 s) raise ValueError or TypeError.

This module re-implements the review/Onward_Study codec principle directly and
does not import from the review folder.  Python standard library only.
"""
from __future__ import annotations

import math
import numbers
import operator
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType

__all__ = [
    "BINS",
    "DEFAULT_N",
    "KINDS",
    "PAYLOAD_BYTES",
    "PHASE11_SEED42",
    "TOP2_LEVELS",
    "advertise",
    "decode_bit",
    "score",
]

DEFAULT_N = 24
MIN_N, MAX_N = 3, 32
MAX_LIFETIME = 60.0

PAYLOAD_BYTES = MappingProxyType(
    {"local": 0, "set1": 1, "two": 1, "degree": 1, "set2": 2, "top2": 4, "set1fixed": 1}
)
KINDS = tuple(PAYLOAD_BYTES)

# Validity bins of the old 1 B spec, in multiples of the HELLO period T.
BINS = (0.0, 0.5, 1.0, 2.0)
EMPTY_VALIDITY = 0.5  # a "no exit" claim has no lifetime witness: 0.5 T
FIXED_VALIDITY = 1.0  # two, degree, set1fixed expire at T

# top2: 8-bit floor quantizer of the excess lifetime t - tau.
# Level 0 is 0 s, levels 1..255 are log-uniform from 5 ms to 60 s (~3.8 %/step).
TOP2_LEVEL_MIN = 0.005
_levels = [0.0] + [
    TOP2_LEVEL_MIN * (MAX_LIFETIME / TOP2_LEVEL_MIN) ** ((c - 1) / 254) for c in range(1, 256)
]
_levels[1], _levels[255] = TOP2_LEVEL_MIN, MAX_LIFETIME
TOP2_LEVELS = tuple(_levels)
del _levels

# Existing Phase11 Predictive Prior, training seed 42, copied verbatim from
# deliverables/predictive_prior_causal_ablation_20260907/extracted/seed_42/
# learned_parameters_and_test_agreement.csv (float32 weights at full precision).
PHASE11_SEED42 = MappingProxyType(
    {
        "geographic_strength": 10.325508117675781,
        "margin_strength": 0.09607432782649994,
        "lifetime_strength": 0.17794808745384216,
        "onward_lifetime_strength": 1.5289967060089111,
        "break_penalty": 8.890244483947754,
        "predictive_weight": 1.0,
        "residual_weight": 0.0,
        # Removed from the Onward score, kept only for traceability:
        "forwardability_binary_strength": 2.3235442638397217,  # exact-path oracle
        "forwardability_count_strength": 1.7160240411758423,  # exact-path oracle
        "queue_headroom_strength": 0.2511565387248993,  # static queue value
    }
)
_G = PHASE11_SEED42["geographic_strength"]
_M = PHASE11_SEED42["margin_strength"]
_L = PHASE11_SEED42["lifetime_strength"]
_O = PHASE11_SEED42["onward_lifetime_strength"]
_B = PHASE11_SEED42["break_penalty"]
_P = PHASE11_SEED42["predictive_weight"]
MARGIN_FLOOR = 0.04
LIFE_FLOOR = 0.20
ONWARD_FLOOR = 0.20


# ----------------------------------------------------------------- validation
def _int(x, name):
    if isinstance(x, bool):
        raise TypeError(f"{name} must be an int, not bool")
    try:
        return operator.index(x)
    except TypeError:
        raise TypeError(f"{name} must be an int, got {type(x).__name__}") from None


def _node(x, n, name):
    i = _int(x, name)
    if not 0 <= i < n:
        raise ValueError(f"{name}={i} is outside the roster [0, {n})")
    return i


def _real(x, name):
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    return float(x)


def _positive(x, name):
    f = _real(x, name)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {f}")
    return f


def _config(kind, n, v, tau, period):
    if not isinstance(kind, str) or kind not in PAYLOAD_BYTES:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    n = _int(n, "n")
    if not MIN_N <= n <= MAX_N:
        raise ValueError(f"n={n} is outside {MIN_N}..{MAX_N}")
    return kind, n, _node(v, n, "v"), _positive(tau, "tau"), _positive(period, "period")


def _lifetimes(lifetimes, n, v):
    if not isinstance(lifetimes, Mapping):
        raise TypeError("lifetimes must be a mapping {neighbor id: lifetime s}")
    out = []
    for w, t in lifetimes.items():
        w = _node(w, n, "neighbor id")
        if w == v:
            raise ValueError("the advertiser cannot list itself as a neighbor")
        t = _real(t, f"lifetimes[{w}]")
        if not (math.isfinite(t) and 0.0 <= t <= MAX_LIFETIME):
            raise ValueError(f"lifetimes[{w}]={t} is outside 0..{MAX_LIFETIME} s")
        out.append((w, t))
    return out


# ------------------------------------------------------------------ exit code
@lru_cache(maxsize=None)
def _codebook(n, v, r):
    """(sets, index, overflow): symbol table of the r-exit code for sender v."""
    others = [w for w in range(n) if w != v]
    sets = [frozenset()]
    for size in range(1, min(r, n - 1) + 1):
        for combo in sorted(combinations(range(n - 1), size), key=lambda c: c[::-1]):
            sets.append(frozenset(others[i] for i in combo))
    overflow = len(sets) if n - 1 > r else None
    return tuple(sets), {s: c for c, s in enumerate(sets)}, overflow


def _encode(n, v, stable, r):
    sets, index, overflow = _codebook(n, v, r)
    return overflow if len(stable) > r else index[frozenset(stable)]


# ------------------------------------------------------------------ advertise
def advertise(kind: str, n: int, v: int, lifetimes: dict[int, float], tau: float, period: float) -> bytes:
    """Beacon extension that v appends to its HELLO; no packet state is used."""
    kind, n, v, tau, period = _config(kind, n, v, tau, period)
    table = _lifetimes(lifetimes, n, v)
    if kind == "local":
        return b""
    if kind == "degree":
        return bytes([int(len(table) >= 2)])
    ranked = sorted(((t, w) for w, t in table if t >= tau), key=lambda p: (-p[0], p[1]))
    if kind == "two":
        return bytes([int(len(ranked) >= 2)])
    if kind == "top2":
        return _pack_top2(ranked, tau)
    r = 2 if kind == "set2" else 1
    code = _encode(n, v, [w for _, w in ranked], r)
    if kind == "set1fixed":
        return bytes([code])
    q = 0
    if ranked:
        bound = ranked[min(len(ranked), r + 1) - 1][0]
        q = max(i for i, b in enumerate(BINS) if bound >= tau + period * b)
    if kind == "set1":
        return bytes([(q << 6) | code])
    return ((q << 14) | code).to_bytes(2, "big")


def _pack_top2(ranked, tau):
    word = min(len(ranked), 3) << 30
    for slot, (t, w) in enumerate(ranked[:2]):
        e = bisect_right(TOP2_LEVELS, t - tau) - 1
        word |= (w << (25 - 5 * slot)) | (e << (12 - 8 * slot))
    return word.to_bytes(4, "big")


# ----------------------------------------------------------------- decode_bit
def decode_bit(
    kind: str,
    n: int,
    v: int,
    payload: bytes,
    u: int,
    prev: int | None,
    visited: frozenset[int],
    age: float,
    tau: float,
    period: float,
) -> int | None:
    """Receiver u's onward bit for candidate v, or None when unknown."""
    kind, n, v, tau, period = _config(kind, n, v, tau, period)
    u = _node(u, n, "u")
    if u == v:
        raise ValueError("the receiver u must differ from the candidate v")
    if prev is not None:
        prev = _node(prev, n, "prev")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes")
    payload = bytes(payload)
    age = _real(age, "age")
    if kind == "top2":
        if isinstance(visited, (str, bytes)) or not isinstance(visited, Iterable):
            raise TypeError("visited must be an iterable of node ids")
        excluded = {_node(x, n, "visited id") for x in visited} | {u}
        if prev is not None:
            excluded.add(prev)
    if kind == "local" or len(payload) != PAYLOAD_BYTES[kind]:
        return None
    if not (math.isfinite(age) and age >= 0.0):
        return None  # clock error
    if kind in ("two", "degree"):
        bit = payload[0]
        return None if bit > 1 or age > period * FIXED_VALIDITY else bit
    if kind == "top2":
        return _read_top2(payload, n, v, excluded, age, period)
    word = int.from_bytes(payload, "big")
    if kind == "set2":
        r, q, reserved, code = 2, word >> 14, (word >> 9) & 0x1F, word & 0x1FF
    else:
        r, q, reserved, code = 1, word >> 6, 0, word & 0x3F
    sets, _, overflow = _codebook(n, v, r)
    if reserved or (code >= len(sets) and code != overflow):
        return None
    if kind == "set1fixed":
        if q or age > period * FIXED_VALIDITY:
            return None
    elif (code == 0 and q) or age > period * (BINS[q] if code else EMPTY_VALIDITY):
        return None
    if code == overflow:
        return 1  # |S| > r >= |E|: an exit survives the exclusion
    excluded = {u} if r == 1 or prev is None else {u, prev}
    return int(bool(sets[code] - excluded))


def _read_top2(payload, n, v, excluded, age, period):
    """1: a listed neighbor outside E is still inside its quantized window
    (age <= e level).  0: no such neighbor, c <= 2 (nobody unlisted) and
    age <= 0.5 T.  None otherwise, e.g. c = 3 with both listed IDs excluded."""
    word = int.from_bytes(payload, "big")
    if word & 0xF:
        return None
    c = word >> 30
    k = min(c, 2)
    ids = ((word >> 25) & 31, (word >> 20) & 31)
    lev = ((word >> 12) & 255, (word >> 4) & 255)
    if any(ids[s] or lev[s] for s in range(k, 2)):
        return None
    if any(ids[s] >= n or ids[s] == v for s in range(k)):
        return None
    if k == 2 and (ids[0] == ids[1] or lev[0] < lev[1]):
        return None
    for s in range(k):
        if ids[s] not in excluded and age <= TOP2_LEVELS[lev[s]]:
            return 1
    if c <= 2 and age <= period * EMPTY_VALIDITY:
        return 0
    return None


# ---------------------------------------------------------------------- score
def score(progress: float, margin: float, life: float, bit: int | None) -> float:
    """Frozen Phase11 seed-42 priority of one candidate, without the exact-path
    forwardability terms and the static queue term::

        z0 = G*progress + P*(M*margin + L*life)
             - P*B*([0.04 - margin]+ + [0.20 - life]+)
        z  = z0                                   if bit is None (neutral)
        z  = G*progress + P*(M*margin + L*life + O*bit)
             - P*B*([0.04 - margin]+ + [0.20 - life]+ + [0.20 - bit]+)

    Inputs are already normalized: progress = 3D distance decrease to the
    destination / horizontal area width (any finite value); margin = 1 - d/R
    and life = lifetime / (5 tau), both clipped to [0, 1] by the caller.
    The operation order matches the old probe's choose(), so bit=None equals
    its 'omit_both_remote' variant and bit=0/1 its 'omit_fwd' variant with the
    queue feature removed.
    """
    progress = _real(progress, "progress")
    margin = _real(margin, "margin")
    life = _real(life, "life")
    if not math.isfinite(progress):
        raise ValueError(f"progress must be finite, got {progress}")
    for name, x in (("margin", margin), ("life", life)):
        if not 0.0 <= x <= 1.0:  # also rejects NaN
            raise ValueError(f"{name}={x} must be a normalized value in [0, 1]")
    deficit = max(MARGIN_FLOOR - margin, 0.0) + max(LIFE_FLOOR - life, 0.0)
    if bit is None:
        return _G * progress + _P * (_M * margin + _L * life) - _P * _B * deficit
    try:
        b = operator.index(bit)
    except TypeError:
        raise TypeError(f"bit must be 0, 1 or None, got {type(bit).__name__}") from None
    if b not in (0, 1):
        raise ValueError(f"bit must be 0, 1 or None, got {b}")
    b = float(b)
    return (
        _G * progress
        + _P * (_M * margin + _L * life + _O * b)
        - _P * _B * (deficit + max(ONWARD_FLOOR - b, 0.0))
    )
