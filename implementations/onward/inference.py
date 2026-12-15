"""Paired stratified analysis for the fixed Onward schedule. Run with -m and --help."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import NormalDist

import numpy as np
import pandas as pd


PLAN = Path(__file__).resolve().parents[2] / "review/Onward_Study/planned_keys.csv.gz"
ARMS = ("local", "local_R", "set1", "set1_R", "two_R", "degree_R", "set2_R", "top2_R")
SPLITS = ("dev", "sizing", "confirm")
POPS = ("bottleneck", "ordinary")
STRATA = ["generator", "speed_mps", "post_tx_pct"]
META = ["split", "population", *STRATA, "replicate", "key128"]
CONN = "connected_at_injection"
BINARY = [CONN, "delivered", "deadline_met"]
COST = ["tx_total_bytes", "control_bytes"]
FIELDS = META + ["policy", *BINARY, "delivery_ms", *COST, "terminal_reason"]
OPTIONAL = ["source", "destination", "data_and_ack_bytes", "attempts", "hops", "backtracks"]
METRICS = ("connected_pdr", "ddr", "pdr", "tx_total_bytes")
REPS = 20_000
Z = NormalDist().inv_cdf
POWER_FACTOR = (Z(.975) + Z(1 - .2 / 6)) ** 2
EXAMPLES = {"bottleneck": (.20, .03), "ordinary": (.005, .003), "cost": (.04, .02)}


def validate(data, split):
    """Require exact key × arm coverage in the requested split, in canonical order."""
    missing = set(FIELDS).difference(data.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if split not in SPLITS or not data["split"].isin(SPLITS).all():
        raise ValueError("unknown split")
    d = data.loc[data["split"] == split, FIELDS + [k for k in OPTIONAL if k in data]].copy()
    plan = pd.read_csv(PLAN, dtype={"key128": str})
    if not plan.key128.is_unique:
        raise ValueError("schedule reuses keys")
    plan = plan.loc[plan["split"] == split].sort_values(["population", *STRATA, "replicate"])
    if len(d) != len(plan) * len(ARMS) or d.duplicated(["key128", "policy"]).any():
        raise ValueError("incomplete or duplicate key-policy pairs")
    if not d.policy.isin(ARMS).all() or not d.key128.isin(plan.key128).all():
        raise ValueError("unknown policy or key outside requested split")
    # Cardinality and uniqueness above imply every scheduled pair is present.
    d = d.set_index(["key128", "policy"]).loc[
        pd.MultiIndex.from_product([plan.key128, ARMS], names=["key128", "policy"])
    ].reset_index()
    for col in META[:-1]:
        if not np.array_equal(d[col].to_numpy(), np.repeat(plan[col].to_numpy(), len(ARMS))):
            raise ValueError(f"schedule mismatch in {col}")
    if not d[BINARY].isin([0, 1]).all().all():
        raise ValueError("expected binary outcomes")
    for col in (CONN, "source", "destination"):
        if col in d:
            paired = d[col].to_numpy().reshape(-1, len(ARMS))
            if not (paired == paired[:, :1]).all():
                raise ValueError(f"{col} differs across paired policies")
    ms = pd.to_numeric(d.delivery_ms.mask(d.delivery_ms == ""), errors="raise")
    if (not np.isfinite(ms.dropna()).all() or (ms < 0).any()
            or not ms.notna().eq(d.delivered).all()
            or not (ms <= 100).eq(d.deadline_met).all()):
        raise ValueError("delivery or 100 ms deadline inconsistent")
    d["delivery_ms"] = ms
    for col in COST + OPTIONAL[2:]:
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="raise")
            x = d[col].to_numpy(dtype=float)
            if not np.isfinite(x).all() or (x < 0).any() or (x % 1 != 0).any():
                raise ValueError(f"invalid counts in {col}")
    if (d.control_bytes > d.tx_total_bytes).any():
        raise ValueError("invalid transmitted/control bytes")
    if "data_and_ack_bytes" in d and not (d.tx_total_bytes == d.control_bytes + d.data_and_ack_bytes).all():
        raise ValueError("byte ledger does not balance")
    if d.terminal_reason.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("missing terminal reason")
    return d


def _means(sums, n):
    """Input columns: connected count, then four consecutive vectors of arm totals."""
    values = sums[:, 1:].reshape(-1, len(METRICS), len(ARMS))
    with np.errstate(divide="ignore", invalid="ignore"):
        values[:, 0, :] /= sums[:, :1]
    values[:, 1:, :] /= n
    return values


def bootstrap_cell(cell, rng, reps):
    """Row 0 is the original estimate. Each draw shares key counts across all arms."""
    def wide(col):
        return cell[col].to_numpy(dtype=float).reshape(-1, len(ARMS))

    c = wide(CONN)[:, :1]
    y = wide("delivered")
    x = np.column_stack((c, c * y, wide("deadline_met"), y, wide("tx_total_bytes")))
    n = len(x)
    sums = np.empty((1 + reps, x.shape[1]))
    sums[0] = x.sum(axis=0)
    # Bounded memory. Count key multiplicities instead of materializing a draw × key × arm cube.
    for start in range(1, reps + 1, 512):
        size = min(512, reps + 1 - start)
        indices = rng.integers(n, size=(size, n), dtype=np.int32)
        indices += np.arange(size, dtype=np.int32)[:, None] * n
        weights = np.bincount(indices.ravel(), minlength=size * n).reshape(size, n)
        sums[start:start + size] = np.einsum("ij,jk->ik", weights.astype(float), x)
    return _means(sums, n)


def interval(values):
    estimate = float(values[0])
    draws = values[1:]
    valid = int(np.isfinite(draws).sum())
    lo = hi = np.nan
    status = "undefined"
    if valid == len(draws) and np.isfinite(estimate):
        lo, hi = np.quantile(draws, [.025, .975])
        status = "degenerate" if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-14) else "ok"
    return dict(estimate=estimate, lower95=lo, upper95=hi, valid_reps=valid, status=status)


def gate(ci, bound, upper=False):
    if ci["status"] != "ok":
        return "hold"
    lo, hi = ci["lower95"], ci["upper95"]
    if any(math.isclose(end, bound, rel_tol=1e-12, abs_tol=1e-14) for end in (lo, hi)):
        return "hold"
    if upper:
        return "pass" if hi < bound else "reject" if lo > bound else "hold"
    return "pass" if lo > bound else "reject" if hi < bound else "hold"


def joint(gates):
    if len(gates) != 6:
        raise ValueError("IUT requires all six gates")
    if "reject" in gates:
        return "reject"
    return "adopt" if all(g == "pass" for g in gates) else "hold"


def required_keys(variance, gap):
    if not (math.isfinite(gap) and gap > 0 and math.isfinite(variance) and variance > 0):
        return None
    return math.ceil(POWER_FACTOR * variance / gap**2)


def holm(p):
    """Undefined comparisons count towards the family size and cannot be significant."""
    p = np.array(p, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def contrasts(pop, estimates, data, primary, secondary):
    # mean over strata FIRST, then ratio of equal-weight means for cost
    local, local_r, one, one_r, *others = estimates.transpose(2, 0, 1)
    main = one_r - local_r
    limit = .005 if pop == "bottleneck" else -.005
    for j, metric in enumerate(METRICS):
        if metric == "pdr":
            continue
        cost = metric == "tx_total_bytes"
        bound = 1.10 if cost else limit
        with np.errstate(divide="ignore", invalid="ignore"):
            values = one_r[:, j] / local_r[:, j] if cost else main[:, j]
        if cost:
            values[~np.isfinite(values)] = np.nan
        col = {"connected_pdr": "delivered", "ddr": "deadline_met", "tx_total_bytes": "tx_total_bytes"}[metric]
        raw = data[col].to_numpy(dtype=float).reshape(-1, len(ARMS))
        delta = raw[:, ARMS.index("set1_R")] - raw[:, ARMS.index("local_R")]
        if metric == "connected_pdr":
            delta = delta[data[CONN].to_numpy()[::len(ARMS)] == 1]
        ci = interval(values)
        gap = (bound - ci["estimate"]) if cost else (ci["estimate"] - bound)
        primary.append(dict(population=pop, metric="tx_ratio" if cost else metric,
                            set1_R=one_r[0, j], local_R=local_r[0, j], **ci,
                            n_higher=int((delta > 0).sum()), n_lower=int((delta < 0).sum()),
                            n_equal=int((delta == 0).sum()),
                            direction="<" if cost else ">", bound=bound,
                            gate=gate(ci, bound, cost),
                            gap=0.0 if abs(gap) < 1e-14 else gap,
                            V=float(np.var(values[1:], ddof=1) * len(data) / len(ARMS))
                            if ci["status"] == "ok" else np.nan))

    comparisons = {"set1_R-local_R": main, "set1-local": one - local,
                   "local_R-local": local_r - local, "set1_R-set1": one_r - one,
                   "interaction": main - (one - local)}
    for policy, other in zip(ARMS[4:], others):
        comparisons[f"set1_R-{policy}"] = one_r - other
    for name, diff in comparisons.items():
        for j, metric in enumerate(METRICS):
            if name == "set1_R-local_R" and metric in ("connected_pdr", "ddr"):
                continue
            v = diff[:, j]
            ci = interval(v)
            # Two-sided null-centered bootstrap; Holm family spans both populations.
            p = np.nan
            if ci["status"] == "ok":
                p = (1 + int((np.abs(v[1:] - v[0]) >= abs(v[0]) - 1e-14).sum())) / len(v)
            secondary.append(dict(population=pop, contrast=name, metric=metric, **ci, p=p))


def power_plan(rows):
    """Pilot-only projection. Do not extrapolate a degenerate bootstrap to N=0."""
    allocation = {}
    stop = False
    for pop in POPS:
        group = [r for r in rows if r["population"] == pop]
        for r in group:
            r["n_required"] = required_keys(r["V"], r["gap"])
            stop |= r["gap"] <= 0
        ns = [r["n_required"] for r in group]
        allocation[pop] = None if None in ns else ((max(ns) + 7) // 8) * 8
        stop |= any(n is not None and n > 40_000 for n in ns)
    total = None if None in allocation.values() else sum(allocation.values())
    stop |= sum(n or 0 for n in allocation.values()) > 40_000
    action = "stop_redesign" if stop else "hold" if total is None else "plan_only"
    return dict(action=action, balanced_keys=allocation, total=total)


def analyze(data, split, reps=REPS, seed=20261214):
    if reps < 2:
        raise ValueError("at least two draws required")
    d = validate(data, split)
    primary, secondary, arms, cells = [], [], [], []
    for index, pop in enumerate(POPS):
        rng = np.random.default_rng([seed, SPLITS.index(split), index])
        sub = d.loc[d.population == pop]
        estimates = np.zeros((reps + 1, len(METRICS), len(ARMS)))
        for cell_id, cell in sub.groupby(STRATA, sort=True):
            sample = bootstrap_cell(cell, rng, reps)
            estimates += sample / 8
            for i, policy in enumerate(ARMS):
                cells.append(dict(population=pop, **dict(zip(STRATA, cell_id)), policy=policy,
                                  keys=len(cell) // len(ARMS), connected=int(cell[CONN].sum() // len(ARMS)),
                                  **dict(zip(METRICS, sample[0, :, i]))))
        contrasts(pop, estimates, sub, primary, secondary)
        for i, policy in enumerate(ARMS):
            arm = sub.loc[sub.policy == policy]
            times = arm.delivery_ms.dropna()
            on_time = int(arm.deadline_met.sum())
            arms.append(dict(population=pop, policy=policy, keys=len(arm),
                             connected=int(arm[CONN].sum()), delivered=len(times), on_time=on_time,
                             **dict(zip(METRICS, estimates[0, :, i])),
                             **{f"mean_{k}": arm[k].mean() for k in OPTIONAL[2:] if k in arm},
                             control_bytes=arm.control_bytes.mean(),
                             bytes_per_on_time=arm.tx_total_bytes.sum() / on_time if on_time else np.nan,
                             delivery_ms_p50=times.quantile(.5), delivery_ms_p95=times.quantile(.95)))
    aux = pd.DataFrame(secondary)
    aux["p_holm"] = holm(aux.p)
    failures = (d.loc[d.delivered == 0].groupby(["population", "policy", "terminal_reason"])
                .size().reset_index(name="failures"))
    diagnostic = joint([r["gate"] for r in primary])
    summary = dict(split=split, keys=len(d) // len(ARMS), rows=len(d), reps=reps, seed=seed,
                   diagnostic_iut="all_pass" if diagnostic == "adopt" else diagnostic,
                   decision="not_confirmatory",
                   power_examples={k: required_keys(*v) for k, v in EXAMPLES.items()})
    if split == "sizing":
        summary["sizing"] = power_plan(primary)
    elif split == "confirm":
        summary["decision"] = diagnostic if reps >= REPS else "hold"
    tables = dict(primary=pd.DataFrame(primary), secondary=aux, methods=pd.DataFrame(arms),
                  strata=pd.DataFrame(cells), failures=failures)
    for table in tables.values():
        table.insert(0, "split", split)
    return summary, tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="paired CSV or CSV.gz")
    parser.add_argument("--out", type=Path, required=True, help="directory for split-prefixed tables and JSON")
    parser.add_argument("--split", choices=SPLITS, required=True, help="complete planned split to analyze")
    parser.add_argument("--reps", type=int, default=REPS, help="bootstrap repetitions (default 20000)")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args(argv)
    try:
        data = pd.read_csv(args.input, usecols=lambda c: c in FIELDS or c in OPTIONAL,
                           dtype={"key128": str}, keep_default_na=False,
                           na_values={"delivery_ms": [""]})
        summary, tables = analyze(data, args.split, args.reps, args.seed)
        for name, path in (("input", args.input), ("plan", PLAN), ("analysis", Path(__file__))):
            with path.open("rb") as stream:
                summary[name + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        summary.update(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
        args.out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(args.out / f"{args.split}_{name}.csv", index=False)
        report = json.dumps(summary, indent=2, allow_nan=False)
        (args.out / f"{args.split}_summary.json").write_text(report + "\n", encoding="utf-8")
        print(report)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
