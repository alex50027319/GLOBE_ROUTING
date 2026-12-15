"""Independent 3D UAV mobility and terrain trace generators for Onward Study.

Generates deterministic, locally-seeded 3D position and velocity trajectories
for 24 UAVs in a 480 x 480 x 80 m domain with communication radius 150 m over
t in [-2.5, +1.0] s at 50 ms intervals (71 steps; packet birth t=0 at index 50).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

NUM_STEPS: int = 71
NUM_NODES: int = 24
DT: float = 0.05
T_START: float = -2.5
T_END: float = 1.0
T0_INDEX: int = 50
COMM_RADIUS: float = 150.0
DOMAIN_BOUNDS: np.ndarray = np.array([480.0, 480.0, 80.0], dtype=np.float64)

_TIMES_REL: np.ndarray = (np.arange(NUM_STEPS, dtype=np.float64) - T0_INDEX) * DT
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_EPS: float = 1e-9


def _make_local_rng(
    key128: str,
    population: str,
    generator: str,
    speed_mps: float,
) -> tuple[np.random.Generator, float]:
    """Validate arguments and build an isolated local numpy RNG."""
    if (
        not isinstance(key128, str)
        or len(key128) != 32
        or any(ch not in _HEX_CHARS for ch in key128)
    ):
        raise ValueError(f"key128 must be a 32-character hex string, got {key128!r}")
    if population not in ("ordinary", "bottleneck"):
        raise ValueError(
            f"population must be 'ordinary' or 'bottleneck', got {population!r}"
        )
    if generator not in ("A", "B"):
        raise ValueError(f"generator must be 'A' or 'B', got {generator!r}")
    if isinstance(speed_mps, bool) or not isinstance(speed_mps, (int, float)):
        raise ValueError(
            f"speed_mps must be a positive finite number, got {speed_mps!r}"
        )
    speed = float(speed_mps)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError(
            f"speed_mps must be a positive finite number, got {speed_mps!r}"
        )

    tag = f"onward-mobility-v1|{key128.lower()}|{population}|{generator}|{speed:.12g}"
    seed_int = int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed_int)), speed


def _random_unit_3d(
    rng: np.random.Generator,
    n: int,
    max_z_ratio: float = 0.25,
) -> np.ndarray:
    """Sample n 3D unit vectors with realistic UAV horizontal/vertical aspect."""
    az = rng.uniform(0.0, 2.0 * math.pi, size=n)
    vz = rng.uniform(-max_z_ratio, max_z_ratio, size=n)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - vz * vz))
    out = np.empty((n, 3), dtype=np.float64)
    out[:, 0] = r_xy * np.cos(az)
    out[:, 1] = r_xy * np.sin(az)
    out[:, 2] = vz
    return out


def _cap_speeds(vel: np.ndarray, max_speed: float) -> np.ndarray:
    """Cap vector norms to max_speed without altering slower vectors."""
    sq = np.sum(vel * vel, axis=-1, keepdims=True)
    norms = np.sqrt(sq)
    scale = np.where(norms > max_speed, max_speed / np.maximum(norms, _EPS), 1.0)
    return vel * scale


def _billiard_trace(
    p0: np.ndarray,
    v0: np.ndarray,
    bounds: np.ndarray = DOMAIN_BOUNDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact time-reversible 3D box-reflected constant-velocity trajectory anchored at t=0."""
    p0_safe = np.clip(p0, 1e-6, bounds - 1e-6)
    u = p0_safe[None, :, :] + _TIMES_REL[:, None, None] * v0[None, :, :]
    period = 2.0 * bounds[None, None, :]
    m = np.mod(u, period)
    reflected = m > bounds[None, None, :]
    pos = np.where(reflected, period - m, m)
    vel = np.where(reflected, -v0[None, :, :], v0[None, :, :])
    np.clip(pos, 0.0, bounds[None, None, :], out=pos)

    at_low = pos <= 0.0
    if np.any(at_low):
        vel = np.where(at_low & (vel < 0.0), -vel, vel)
    at_high = pos >= bounds[None, None, :]
    if np.any(at_high):
        vel = np.where(at_high & (vel > 0.0), -vel, vel)
    return pos, vel


def _rwp_trace(
    rng: np.random.Generator,
    low: np.ndarray,
    high: np.ndarray,
    min_speed: float,
    max_speed: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast continuous-time 3D Random Waypoint supporting multiple waypoint transitions."""
    n_entities = low.shape[0]
    span = high - low
    pos = low + rng.random((n_entities, 3)) * span
    target = low + rng.random((n_entities, 3)) * span
    spd = rng.uniform(min_speed, max_speed, size=n_entities)

    diff = target - pos
    dist = np.sqrt(np.sum(diff * diff, axis=1))
    zero_mask = dist <= _EPS
    while np.any(zero_mask):
        cnt = int(np.sum(zero_mask))
        target[zero_mask] = low[zero_mask] + rng.random((cnt, 3)) * span[zero_mask]
        spd[zero_mask] = rng.uniform(min_speed, max_speed, size=cnt)
        diff = target - pos
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        zero_mask = dist <= _EPS

    vel = diff * (spd / dist)[:, None]
    step_dist = spd * DT
    step_vec = vel * DT

    positions = np.empty((NUM_STEPS, n_entities, 3), dtype=np.float64)
    velocities = np.empty((NUM_STEPS, n_entities, 3), dtype=np.float64)

    for k in range(NUM_STEPS):
        positions[k] = pos
        velocities[k] = vel
        if k == NUM_STEPS - 1:
            break

        arrived = step_dist >= dist
        if not np.any(arrived):
            pos = pos + step_vec
            dist = dist - step_dist
        else:
            not_arr = ~arrived
            if np.any(not_arr):
                pos[not_arr] += step_vec[not_arr]
                dist[not_arr] -= step_dist[not_arr]
            for idx in np.flatnonzero(arrived):
                rem_t = DT
                p_i = pos[idx].copy()
                t_i = target[idx].copy()
                s_i = float(spd[idx])
                lo_i = low[idx]
                sp_i = span[idx]
                while rem_t > 1e-12:
                    dx = t_i[0] - p_i[0]
                    dy = t_i[1] - p_i[1]
                    dz = t_i[2] - p_i[2]
                    d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d_len <= _EPS:
                        t_i = lo_i + rng.random(3) * sp_i
                        s_i = float(rng.uniform(min_speed, max_speed))
                        continue
                    travel = s_i * rem_t
                    if travel < d_len:
                        inv = travel / d_len
                        p_i[0] += dx * inv
                        p_i[1] += dy * inv
                        p_i[2] += dz * inv
                        rem_t = 0.0
                    else:
                        p_i = t_i.copy()
                        rem_t -= d_len / s_i
                        t_i = lo_i + rng.random(3) * sp_i
                        s_i = float(rng.uniform(min_speed, max_speed))
                while True:
                    dx = t_i[0] - p_i[0]
                    dy = t_i[1] - p_i[1]
                    dz = t_i[2] - p_i[2]
                    d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d_len > _EPS:
                        break
                    t_i = lo_i + rng.random(3) * sp_i
                    s_i = float(rng.uniform(min_speed, max_speed))
                pos[idx] = p_i
                target[idx] = t_i
                spd[idx] = s_i
                dist[idx] = d_len
                inv_d = s_i / d_len
                vel[idx, 0] = dx * inv_d
                vel[idx, 1] = dy * inv_d
                vel[idx, 2] = dz * inv_d
                step_dist[idx] = s_i * DT
                step_vec[idx] = vel[idx] * DT

        np.clip(pos, low, high, out=pos)

    return positions, velocities


def _permute_nodes(
    rng: np.random.Generator,
    positions: np.ndarray,
    velocities: np.ndarray,
    src_local: int,
    dst_local: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Randomly permute node IDs so IDs carry zero structural or role information."""
    perm = rng.permutation(NUM_NODES)
    inv_perm = np.empty(NUM_NODES, dtype=np.intp)
    inv_perm[perm] = np.arange(NUM_NODES, dtype=np.intp)
    out_pos = np.ascontiguousarray(positions[:, perm, :], dtype=np.float64)
    out_vel = np.ascontiguousarray(velocities[:, perm, :], dtype=np.float64)
    return out_pos, out_vel, int(inv_perm[src_local]), int(inv_perm[dst_local])


def _gen_ordinary_a(
    rng: np.random.Generator,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Ordinary A: 3D Random Waypoint with uniform endpoints and no connectivity filtering."""
    low = np.zeros((NUM_NODES, 3), dtype=np.float64)
    high = np.broadcast_to(DOMAIN_BOUNDS, (NUM_NODES, 3)).copy()
    positions, velocities = _rwp_trace(
        rng,
        low=low,
        high=high,
        min_speed=0.60 * speed_mps,
        max_speed=1.00 * speed_mps,
    )
    pair = rng.choice(NUM_NODES, size=2, replace=False)
    return positions, velocities, int(pair[0]), int(pair[1])


def _gen_ordinary_b(
    rng: np.random.Generator,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Ordinary B: 3D Reference Point Group Mobility (clustered swarms)."""
    n_clusters = int(rng.integers(3, 6))  # 3, 4, or 5 clusters
    sizes = np.full(n_clusters, 3, dtype=np.intp)
    extras = rng.integers(0, n_clusters, size=NUM_NODES - 3 * n_clusters)
    np.add.at(sizes, extras, 1)

    r_xy = rng.uniform(30.0, 68.0, size=n_clusters)
    r_z = rng.uniform(8.0, 18.0, size=n_clusters)
    c_low = np.column_stack((r_xy, r_xy, r_z))
    c_high = DOMAIN_BOUNDS[None, :] - c_low

    c_pos, c_vel = _rwp_trace(
        rng,
        low=c_low,
        high=c_high,
        min_speed=0.55 * speed_mps,
        max_speed=0.80 * speed_mps,
    )

    cluster_id = np.repeat(np.arange(n_clusters, dtype=np.intp), sizes)
    o_bound = c_low[cluster_id]

    o_pos, o_vel = _rwp_trace(
        rng,
        low=-o_bound,
        high=o_bound,
        min_speed=0.06 * speed_mps,
        max_speed=0.20 * speed_mps,
    )

    positions = c_pos[:, cluster_id, :] + o_pos
    velocities = c_vel[:, cluster_id, :] + o_vel
    np.clip(positions, 0.0, DOMAIN_BOUNDS[None, None, :], out=positions)

    perm = rng.permutation(NUM_NODES)
    positions = np.ascontiguousarray(positions[:, perm, :], dtype=np.float64)
    velocities = np.ascontiguousarray(velocities[:, perm, :], dtype=np.float64)
    pair = rng.choice(NUM_NODES, size=2, replace=False)
    return positions, velocities, int(pair[0]), int(pair[1])


def _fit_core_rigid(
    pts: np.ndarray,
    margin_xy: float = 10.0,
    margin_z: float = 6.0,
) -> np.ndarray:
    """Translate a core formation rigidly to fit inside the domain, then clip safely."""
    lo = np.array([margin_xy, margin_xy, margin_z], dtype=np.float64)
    hi = DOMAIN_BOUNDS - lo
    p_min = np.min(pts, axis=0)
    p_max = np.max(pts, axis=0)
    shift = np.zeros(3, dtype=np.float64)
    for d in range(3):
        span = p_max[d] - p_min[d]
        avail = hi[d] - lo[d]
        if span <= avail:
            # Place formation with a small randomized slack inside feasible shift range
            if p_min[d] < lo[d]:
                shift[d] = lo[d] - p_min[d]
            elif p_max[d] > hi[d]:
                shift[d] = hi[d] - p_max[d]
        else:
            shift[d] = 0.5 * (DOMAIN_BOUNDS[d] - (p_min[d] + p_max[d]))
    return np.clip(pts + shift[None, :], 2.0, DOMAIN_BOUNDS - 2.0)


def _sample_flank_points(
    rng: np.random.Generator,
    count: int,
    avoid_pts: np.ndarray,
    shortcut_prob: float = 0.16,
) -> np.ndarray:
    """Sample roaming flank UAVs; mostly avoid masking the bottleneck, allow occasional shortcuts."""
    out = np.empty((count, 3), dtype=np.float64)
    lo = np.array([15.0, 15.0, 6.0], dtype=np.float64)
    span = np.array([450.0, 450.0, 68.0], dtype=np.float64)
    thresh2 = (COMM_RADIUS + 8.0) ** 2
    for i in range(count):
        allow_anywhere = rng.random() < shortcut_prob
        pt = lo + rng.random(3) * span
        if not allow_anywhere:
            for _ in range(14):
                diff = avoid_pts - pt[None, :]
                if float(np.min(np.sum(diff * diff, axis=1))) >= thresh2:
                    break
                pt = lo + rng.random(3) * span
        out[i] = pt
    return out


def _place_back_cluster(
    rng: np.random.Generator,
    n_peers: int,
    anchor: np.ndarray,
    outward_dir: np.ndarray,
    e_y: np.ndarray,
    min_back: float = 42.0,
    max_back: float = 78.0,
    lat_span: float = 48.0,
) -> np.ndarray:
    """Place cluster peers behind an anchor so they connect to anchor without bridging forward."""
    if n_peers <= 0:
        return np.empty((0, 3), dtype=np.float64)
    back = rng.uniform(min_back, max_back, size=n_peers)
    lat = rng.uniform(-lat_span, lat_span, size=n_peers)
    dz = rng.uniform(-14.0, 14.0, size=n_peers)
    pts = anchor[None, :] + back[:, None] * outward_dir[None, :] + lat[:, None] * e_y[None, :]
    pts[:, 2] = np.clip(pts[:, 2] + dz, 8.0, 72.0)
    return pts


def _build_detour_relays(
    rng: np.random.Generator,
    p_fork: np.ndarray,
    p_dst_gw: np.ndarray,
    ax_x: np.ndarray,
    ax_y: np.ndarray,
    side: float,
    n_relays: int,
    ang_first: float,
    r_first: float,
    jitter_xy: float = 13.0,
) -> np.ndarray:
    """Place n_relays (1..3) arching from p_fork via polar first hop s1 to p_dst_gw."""
    relays = np.empty((n_relays, 3), dtype=np.float64)
    dir_s1 = math.cos(ang_first) * ax_x + math.sin(ang_first) * ax_y
    s1 = p_fork + r_first * dir_s1 + np.array([0.0, 0.0, float(rng.uniform(-10.0, 10.0))])
    s1[2] = float(np.clip(s1[2], 10.0, 70.0))
    relays[0] = s1

    if n_relays >= 2:
        rem_n = n_relays - 1
        t_vals = (np.arange(rem_n, dtype=np.float64) + 1.0) / (rem_n + 1.0)
        bow = float(rng.uniform(22.0, 52.0)) * side
        pts = (
            (1.0 - t_vals[:, None]) * s1[None, :]
            + t_vals[:, None] * p_dst_gw[None, :]
            + (bow * np.sin(math.pi * t_vals))[:, None] * ax_y[None, :]
        )
        jit = rng.normal(0.0, np.array([jitter_xy, jitter_xy, 6.0]), size=(rem_n, 3))
        jit[:, :2] = np.clip(jit[:, :2], -28.0, 28.0)
        pts += jit
        pts[:, 2] = np.clip(pts[:, 2], 10.0, 70.0)
        relays[1:] = pts
    return relays


def _gen_bottleneck_a(
    rng: np.random.Generator,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Bottleneck A: dual forward branches where one is a structural dead-end or loopback."""
    h_good = int(rng.integers(2, 5))  # 2, 3, or 4 hops between gateways
    n_good = h_good - 1  # 1, 2, or 3 relays

    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    e_x = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
    e_y = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
    side = 1.0 if rng.random() < 0.5 else -1.0

    # Available corridor span along e_x while keeping back clusters inside box
    max_axis = min(
        456.0 / max(abs(e_x[0]), 1e-6),
        456.0 / max(abs(e_x[1]), 1e-6),
    )
    max_d_sd = max(230.0, max_axis - 140.0)
    if h_good == 2:
        d_lo, d_hi = 205.0, min(250.0, max_d_sd)
    elif h_good == 3:
        d_lo, d_hi = 255.0, min(335.0, max_d_sd)
    else:
        d_lo, d_hi = min(310.0, max_d_sd - 15.0), min(395.0, max_d_sd)
    d_sd = float(rng.uniform(min(d_lo, d_hi - 5.0), max(d_lo + 5.0, d_hi)))

    # Dead-end variant: 0=1-hop isolated tip, 1=2-hop cul-de-sac, 2=loopback pocket
    u_var = float(rng.random())
    if h_good == 2:
        variant = 0 if u_var < 0.68 else 2
    elif u_var < 0.52:
        variant = 0
    elif u_var < 0.78:
        variant = 1
    else:
        variant = 2
    n_dead = 1 if variant == 0 else 2
    n_roam = int(rng.integers(1, 3))

    rem = NUM_NODES - n_good - n_dead - n_roam
    n_src = rem // 2 + int(rng.integers(-1, 2))
    n_src = max(5, min(rem - 5, n_src))
    n_dst = rem - n_src

    mid = np.array(
        [
            float(rng.uniform(210.0, 270.0)),
            float(rng.uniform(210.0, 270.0)),
            float(rng.uniform(28.0, 52.0)),
        ],
        dtype=np.float64,
    )
    dz_sd = float(rng.uniform(-12.0, 12.0))
    p_fork = mid - 0.5 * d_sd * e_x - np.array([0.0, 0.0, 0.5 * dz_sd])
    p_dst_gw = mid + 0.5 * d_sd * e_x + np.array([0.0, 0.0, 0.5 * dz_sd])

    p0 = np.empty((NUM_NODES, 3), dtype=np.float64)
    v0 = np.empty((NUM_NODES, 3), dtype=np.float64)

    p0[0] = p_fork
    p0[1:n_src] = _place_back_cluster(rng, n_src - 1, p_fork, -e_x, e_y)
    src_local = 0 if rng.random() < 0.75 else int(rng.integers(1, n_src))

    dst_start = n_src
    p0[dst_start] = p_dst_gw
    p0[dst_start + 1 : dst_start + n_dst] = _place_back_cluster(rng, n_dst - 1, p_dst_gw, e_x, e_y)
    dst_local = dst_start if rng.random() < 0.50 else int(rng.integers(dst_start + 1, dst_start + n_dst))

    # Balance forward angles so neither dead-end nor open branch trivially dominates greedy progress
    if rng.random() < 0.62:
        # Dead-end more aligned with direct axis, open corridor arches wider
        ang_dead = float(rng.uniform(0.18, 0.45)) * (-side)
        ang_good = float(rng.uniform(0.88, 1.24)) * side
    else:
        # Comparable or reversed alignment
        ang_dead = float(rng.uniform(0.42, 0.78)) * (-side)
        ang_good = float(rng.uniform(0.62, 1.00)) * side

    r_good1 = float(rng.uniform(110.0, 140.0)) if h_good > 2 else float(rng.uniform(118.0, 142.0))
    cursor = n_src + n_dst
    good_relays = _build_detour_relays(
        rng,
        p_fork,
        p_dst_gw,
        e_x,
        e_y,
        side=side,
        n_relays=n_good,
        ang_first=ang_good,
        r_first=r_good1,
        jitter_xy=14.0,
    )
    p0[cursor : cursor + n_good] = good_relays
    cursor += n_good

    # Dead-end / loopback branch
    dead_start = cursor
    r1 = float(rng.uniform(114.0, 142.0))
    dir1 = math.cos(ang_dead) * e_x + math.sin(ang_dead) * e_y
    d1 = p_fork + r1 * dir1 + np.array([0.0, 0.0, float(rng.uniform(-10.0, 10.0))])
    # Keep d1 genuinely short of destination cluster (prevent accidental 1-hop completion unless ambient bridges)
    if float(np.linalg.norm(d1 - p_dst_gw)) < COMM_RADIUS + 14.0:
        d1 = p_fork + float(rng.uniform(108.0, 128.0)) * (math.cos(0.68 * (-side)) * e_x + math.sin(0.68 * (-side)) * e_y)
        d1[2] = float(np.clip(p_fork[2] + rng.uniform(-8.0, 8.0), 10.0, 70.0))
    d1[2] = float(np.clip(d1[2], 10.0, 70.0))
    p0[dead_start] = d1

    if variant == 1:
        r2 = float(rng.uniform(96.0, 134.0))
        ang2 = float(rng.uniform(0.85, 1.40)) * (-side)
        dir2 = math.cos(ang2) * e_x + math.sin(ang2) * e_y
        d2 = d1 + r2 * dir2 + np.array([0.0, 0.0, float(rng.uniform(-10.0, 10.0))])
        if float(np.linalg.norm(d2 - p_dst_gw)) < COMM_RADIUS + 14.0:
            d2 = d1 + r2 * (0.12 * e_x + 0.99 * (-side) * e_y)
        d2[2] = float(np.clip(d2[2], 10.0, 70.0))
        p0[dead_start + 1] = d2
    elif variant == 2:
        r_lp = float(rng.uniform(82.0, 122.0))
        ang_lp = float(rng.uniform(1.85, 2.55)) * (-side)
        dir_lp = math.cos(ang_lp) * e_x + math.sin(ang_lp) * e_y
        d_lp = d1 + r_lp * dir_lp + np.array([0.0, 0.0, float(rng.uniform(-10.0, 10.0))])
        d_lp[2] = float(np.clip(d_lp[2], 10.0, 70.0))
        p0[dead_start + 1] = d_lp
    cursor += n_dead

    core_count = cursor
    p0[:core_count] = _fit_core_rigid(p0[:core_count], margin_xy=10.0, margin_z=6.0)

    if n_roam > 0:
        avoid = p0[dead_start : dead_start + n_dead]
        p0[core_count:] = _sample_flank_points(rng, n_roam, avoid_pts=avoid, shortcut_prob=0.16)

    v_group = _random_unit_3d(rng, 1, max_z_ratio=0.16)[0] * float(
        rng.uniform(0.55 * speed_mps, 0.78 * speed_mps)
    )
    core_dv = _random_unit_3d(rng, core_count, max_z_ratio=0.22) * rng.uniform(
        0.04 * speed_mps, 0.18 * speed_mps, size=(core_count, 1)
    )
    v0[:core_count] = _cap_speeds(v_group[None, :] + core_dv, speed_mps)

    if n_roam > 0:
        roam_spd = rng.uniform(0.55 * speed_mps, 1.00 * speed_mps, size=(n_roam, 1))
        v0[core_count:] = _random_unit_3d(rng, n_roam, max_z_ratio=0.25) * roam_spd

    t_shift = float(rng.uniform(-0.10, 0.10))
    p0_shifted = np.clip(p0 - v0 * t_shift, 2.0, DOMAIN_BOUNDS - 2.0)

    positions, velocities = _billiard_trace(p0_shifted, v0)
    return _permute_nodes(rng, positions, velocities, src_local, dst_local)


def _gen_bottleneck_b(
    rng: np.random.Generator,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Bottleneck B: time-varying mobile bottleneck with distinct relay departure times."""
    mech = int(rng.integers(0, 2))  # 0: 1-relay departing bridge; 1: 2-relay departing onward hop
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    e_x = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
    e_y = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
    side = 1.0 if rng.random() < 0.5 else -1.0

    n_fast = 1 if mech == 0 else 2
    n_stable = 2 if mech == 0 else int(rng.integers(2, 4))
    n_roam = int(rng.integers(1, 3))

    rem = NUM_NODES - n_fast - n_stable - n_roam
    n_src = rem // 2 + int(rng.integers(-1, 2))
    n_src = max(5, min(rem - 5, n_src))
    n_dst = rem - n_src

    p0 = np.empty((NUM_NODES, 3), dtype=np.float64)
    v0 = np.empty((NUM_NODES, 3), dtype=np.float64)

    # Shared cluster base velocity (leaves headroom for high relative velocity <= speed_mps)
    v_base = _random_unit_3d(rng, 1, max_z_ratio=0.14)[0] * float(
        rng.uniform(0.42 * speed_mps, 0.60 * speed_mps)
    )
    cluster_dv = _random_unit_3d(rng, n_src + n_dst, max_z_ratio=0.16) * rng.uniform(
        0.03 * speed_mps, 0.11 * speed_mps, size=(n_src + n_dst, 1)
    )
    v0[: n_src + n_dst] = _cap_speeds(v_base[None, :] + cluster_dv, speed_mps)

    dst_start = n_src
    v_gw = v0[dst_start]

    p_fork = np.array([240.0, 240.0, float(rng.uniform(28.0, 52.0))], dtype=np.float64)

    # Target exit time t_break_1 randomized around t=0:
    # spans just-broken (-0.08..0), <tau (0..0.05), short LET (0.05..0.26), and surviving (>0.26)
    if rng.random() < 0.84:
        t_break_1 = float(rng.uniform(-0.08, 0.26))
    else:
        t_break_1 = float(rng.uniform(0.26, 0.60))

    cursor = n_src + n_dst
    fast_start = cursor

    # Balance entry angles between fast-breaking branch and stable branch
    if rng.random() < 0.62:
        ang_f1 = float(rng.uniform(0.18, 0.42)) * (-side)
        ang_s1 = float(rng.uniform(0.96, 1.28)) * side
    else:
        ang_f1 = float(rng.uniform(0.38, 0.66)) * (-side)
        ang_s1 = float(rng.uniform(0.72, 1.05)) * side

    r_f1 = float(rng.uniform(116.0, 140.0))
    dir_f1 = math.cos(ang_f1) * e_x + math.sin(ang_f1) * e_y
    p_r1 = p_fork + r_f1 * dir_f1 + np.array([0.0, 0.0, float(rng.uniform(-7.0, 7.0))])
    p_r1[2] = float(np.clip(p_r1[2], 14.0, 66.0))

    if mech == 0:
        # Mechanism 0: p_fork -> r1 -> p_dst_gw; (r1, p_dst_gw) exits radius R at t_break_1
        ang_dep = math.pi + float(rng.uniform(-0.75, 0.75))
        vz_r1 = float(rng.uniform(-0.14, 0.14))
        rxy_r1 = math.sqrt(max(0.0, 1.0 - vz_r1 * vz_r1))
        dir_v1 = rxy_r1 * (math.cos(ang_dep) * e_x + math.sin(ang_dep) * e_y) + np.array([0.0, 0.0, vz_r1])
        v_r1 = dir_v1 * float(rng.uniform(0.84 * speed_mps, 1.00 * speed_mps))
        dv = v_gw - v_r1
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm < 0.55 * speed_mps:
            v_r1 = _cap_speeds(v_gw - 0.95 * speed_mps * e_x, speed_mps)
            dv = v_gw - v_r1
            dv_norm = float(np.linalg.norm(dv))
        dv_unit = dv / max(dv_norm, _EPS)

        u_raw = math.cos(0.18 * side) * e_x + math.sin(0.18 * side) * e_y + np.array([0.0, 0.0, float(rng.uniform(-0.07, 0.07))])
        u_raw /= max(float(np.linalg.norm(u_raw)), _EPS)
        if float(np.dot(u_raw, dv_unit)) < 0.50:
            u_raw = u_raw + 0.95 * dv_unit
            u_raw /= max(float(np.linalg.norm(u_raw)), _EPS)

        p_dst_gw = p_r1 + COMM_RADIUS * u_raw - dv * t_break_1
        p_dst_gw[2] = float(np.clip(p_dst_gw[2], 14.0, 66.0))
        p0[fast_start] = p_r1
        v0[fast_start] = _cap_speeds(v_r1, speed_mps)
    else:
        # Mechanism 1: p_fork -> r1 -> r2 -> p_dst_gw; r1 moves with v_base, r2 exits at t_break_1
        v_r1 = _cap_speeds(
            v_base + _random_unit_3d(rng, 1, max_z_ratio=0.14)[0] * float(rng.uniform(0.03, 0.11) * speed_mps),
            speed_mps,
        )
        p0[fast_start] = p_r1
        v0[fast_start] = v_r1

        ang_dep = float(rng.uniform(-0.75, 0.75))
        vz_r2 = float(rng.uniform(-0.14, 0.14))
        rxy_r2 = math.sqrt(max(0.0, 1.0 - vz_r2 * vz_r2))
        dir_v2 = rxy_r2 * (math.cos(ang_dep) * e_x + math.sin(ang_dep) * e_y) + np.array([0.0, 0.0, vz_r2])
        v_r2 = dir_v2 * float(rng.uniform(0.84 * speed_mps, 1.00 * speed_mps))
        dv = v_r2 - v_r1
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm < 0.55 * speed_mps:
            v_r2 = _cap_speeds(v_r1 + 0.95 * speed_mps * e_x, speed_mps)
            dv = v_r2 - v_r1
            dv_norm = float(np.linalg.norm(dv))
        dv_unit = dv / max(dv_norm, _EPS)

        u_raw = math.cos(-0.10 * side) * e_x + math.sin(-0.10 * side) * e_y + np.array([0.0, 0.0, float(rng.uniform(-0.07, 0.07))])
        u_raw /= max(float(np.linalg.norm(u_raw)), _EPS)
        if float(np.dot(u_raw, dv_unit)) < 0.50:
            u_raw = u_raw + 0.95 * dv_unit
            u_raw /= max(float(np.linalg.norm(u_raw)), _EPS)

        p_r2 = p_r1 + COMM_RADIUS * u_raw - dv * t_break_1
        p_r2[2] = float(np.clip(p_r2[2], 12.0, 68.0))
        p0[fast_start + 1] = p_r2
        v0[fast_start + 1] = _cap_speeds(v_r2, speed_mps)

        # Place p_dst_gw 1 hop past r2, slightly angled toward +side to keep total span compact
        r_2d = float(rng.uniform(76.0, 118.0))
        ang_2d = float(rng.uniform(0.10, 0.65)) * side
        p_dst_gw = p_r2 + r_2d * (math.cos(ang_2d) * e_x + math.sin(ang_2d) * e_y)
        p_dst_gw[2] = float(np.clip(p_r2[2] + rng.uniform(-9.0, 9.0), 14.0, 66.0))
    cursor += n_fast

    axis_vec = p_dst_gw - p_fork
    axis_xy = np.array([axis_vec[0], axis_vec[1], 0.0], dtype=np.float64)
    axis_len = float(np.linalg.norm(axis_xy))
    ax_x = axis_xy / max(axis_len, _EPS)
    ax_y = np.array([-ax_x[1], ax_x[0], 0.0], dtype=np.float64)
    if float(np.dot(ax_y, e_y)) < 0.0:
        ax_y = -ax_y

    p0[0] = p_fork
    p0[1:n_src] = _place_back_cluster(rng, n_src - 1, p_fork, -ax_x, ax_y)
    src_local = 0 if rng.random() < 0.78 else int(rng.integers(1, n_src))

    p0[dst_start] = p_dst_gw
    p0[dst_start + 1 : dst_start + n_dst] = _place_back_cluster(rng, n_dst - 1, p_dst_gw, ax_x, ax_y)
    dst_local = dst_start if rng.random() < 0.55 else int(rng.integers(dst_start + 1, dst_start + n_dst))

    # Branch 2: Longer-lived / differently-timed mobile detour via polar first hop s1
    r_s1 = float(rng.uniform(112.0, 138.0))
    stable_relays = _build_detour_relays(
        rng,
        p_fork,
        p_dst_gw,
        ax_x,
        ax_y,
        side=side,
        n_relays=n_stable,
        ang_first=ang_s1,
        r_first=r_s1,
        jitter_xy=12.0,
    )
    p0[cursor : cursor + n_stable] = stable_relays

    has_late_drift = rng.random() < 0.55
    late_idx = int(rng.integers(0, n_stable)) if has_late_drift else -1
    for k in range(n_stable):
        if k == late_idx:
            drift = _random_unit_3d(rng, 1, max_z_ratio=0.14)[0] * float(
                rng.uniform(0.22 * speed_mps, 0.40 * speed_mps)
            )
            v0[cursor + k] = _cap_speeds(v_base + drift, speed_mps)
        else:
            dv_k = _random_unit_3d(rng, 1, max_z_ratio=0.14)[0] * float(
                rng.uniform(0.03 * speed_mps, 0.12 * speed_mps)
            )
            v0[cursor + k] = _cap_speeds(v_base + dv_k, speed_mps)
    cursor += n_stable

    core_count = cursor
    p0[:core_count] = _fit_core_rigid(p0[:core_count], margin_xy=10.0, margin_z=6.0)

    if n_roam > 0:
        avoid = p0[fast_start : fast_start + 1]
        p0[core_count:] = _sample_flank_points(rng, n_roam, avoid_pts=avoid, shortcut_prob=0.16)
        roam_spd = rng.uniform(0.50 * speed_mps, 1.00 * speed_mps, size=(n_roam, 1))
        v0[core_count:] = _random_unit_3d(rng, n_roam, max_z_ratio=0.25) * roam_spd

    positions, velocities = _billiard_trace(p0, v0)
    return _permute_nodes(rng, positions, velocities, src_local, dst_local)


def make_trace(
    key128: str,
    population: str,
    generator: str,
    speed_mps: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Generate a 3D UAV FANET mobility trace for one key and regime.

    Args:
        key128: 32-character hexadecimal key string.
        population: 'ordinary' or 'bottleneck'.
        generator: 'A' or 'B'.
        speed_mps: Positive nominal UAV speed scale in m/s (typically 10 or 30).

    Returns:
        Tuple (positions, velocities, source, destination):
            positions: float64 array of shape (71, 24, 3) in meters within
                [0, 480] x [0, 480] x [0, 80] for t in [-2.5, +1.0] s (dt=0.05 s,
                packet birth t=0 at index 50).
            velocities: float64 array of shape (71, 24, 3) in m/s.
            source: Python int node ID in [0, 23].
            destination: Python int node ID in [0, 23], distinct from source.
    """
    rng, speed = _make_local_rng(key128, population, generator, speed_mps)
    if population == "ordinary":
        if generator == "A":
            return _gen_ordinary_a(rng, speed)
        return _gen_ordinary_b(rng, speed)
    if generator == "A":
        return _gen_bottleneck_a(rng, speed)
    return _gen_bottleneck_b(rng, speed)
