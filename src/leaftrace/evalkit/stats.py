"""Cluster bootstrap CIs, Wilson score intervals, and 4-tier KPI verdicts."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence

import numpy as np

from leaftrace.constants import SEED


def cluster_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    group_ids: Sequence[Hashable],
    n_resamples: int = 2000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute cluster-level bootstrap confidence interval (point, ci_lo, ci_hi)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    if len(group_ids) != vals.size:
        raise ValueError(
            f"Length mismatch: values ({vals.size}) vs group_ids ({len(group_ids)})"
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    grouped: dict[Hashable, list[float]] = defaultdict(list)
    for val, gid in zip(vals, group_ids, strict=True):
        grouped[gid].append(float(val))

    ordered_keys = sorted(grouped.keys(), key=lambda k: str(k))
    group_sums = np.array([sum(grouped[k]) for k in ordered_keys], dtype=np.float64)
    group_counts = np.array([len(grouped[k]) for k in ordered_keys], dtype=np.float64)
    n_groups = len(ordered_keys)

    point = float(np.mean(vals))
    if n_groups == 1:
        return (point, point, point)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_resamples, n_groups))
    boot_means = group_sums[idx].sum(axis=1) / group_counts[idx].sum(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return (point, lo, hi)


def paired_cluster_bootstrap_diff(
    metric_a: Sequence[float] | np.ndarray,
    metric_b: Sequence[float] | np.ndarray,
    group_ids: Sequence[Hashable],
    n_resamples: int = 2000,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute paired cluster bootstrap CI for mean(metric_a - metric_b)."""
    arr_a = np.asarray(metric_a, dtype=np.float64)
    arr_b = np.asarray(metric_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: metric_a {arr_a.shape} vs metric_b {arr_b.shape}")
    diffs = arr_a - arr_b
    return cluster_bootstrap_ci(
        diffs,
        group_ids,
        n_resamples=n_resamples,
        seed=seed,
        alpha=alpha,
    )


def wilson_ci(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Compute Wilson score binomial proportion CI (rate, ci_lo, ci_hi)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not (0 <= successes <= n):
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    if z <= 0.0:
        raise ValueError(f"z must be positive, got {z}")

    p = float(successes) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == n else min(1.0, center + half)
    return (p, lo, hi)


def four_tier_verdict(
    ci_lo: float,
    ci_hi: float,
    threshold: float,
    higher_is_better: bool = True,
    point: float | None = None,
) -> str:
    """Classify a confidence interval against a KPI threshold into 4 tiers.

    Returns one of: 'PASS_CERTAIN', 'PASS_BORDERLINE', 'FAIL_BORDERLINE', 'FAIL_CERTAIN'.
    When the CI crosses the threshold, uses `point` (or CI midpoint if omitted) to
    distinguish PASS_BORDERLINE from FAIL_BORDERLINE.
    """
    if ci_lo > ci_hi:
        raise ValueError(f"Invalid CI bounds: ci_lo ({ci_lo}) > ci_hi ({ci_hi})")
    est = 0.5 * (ci_lo + ci_hi) if point is None else float(point)

    if higher_is_better:
        if ci_lo >= threshold:
            return "PASS_CERTAIN"
        if ci_hi < threshold:
            return "FAIL_CERTAIN"
        return "PASS_BORDERLINE" if est >= threshold else "FAIL_BORDERLINE"

    if ci_hi <= threshold:
        return "PASS_CERTAIN"
    if ci_lo > threshold:
        return "FAIL_CERTAIN"
    return "PASS_BORDERLINE" if est <= threshold else "FAIL_BORDERLINE"
