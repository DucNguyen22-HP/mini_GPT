"""Scaling analysis for GPT models across sizes (XS, S, M, L, XL)."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

SIZE_ORDER = ("XS", "S", "M", "L", "XL")
POINT_COLUMNS = ("size", "n_seeds", "N", "mean_nll", "std_nll")

_SCALING_NAME_RE = re.compile(r"^(xs|s|m)(?:_seed(\d+))?$", re.IGNORECASE)


def _infer_scaling_size(name: str) -> str | None:
    match = _SCALING_NAME_RE.match(name.strip())
    if not match:
        return None
    return match.group(1).upper()


def load_points_by_seed(results_dir: Path | str) -> dict[str, list[dict[str, Any]]]:
    """Load raw per-seed test evaluation records grouped by model size."""
    results_path = Path(results_dir)
    grouped: dict[str, list[dict[str, Any]]] = {size: [] for size in SIZE_ORDER}

    scaling_dir = results_path / "scaling"
    if scaling_dir.is_dir():
        for path in sorted(scaling_dir.glob("*.json")):
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            raw_name = str(data.get("name", path.stem))
            size = _infer_scaling_size(raw_name) or _infer_scaling_size(path.stem)
            if size is None:
                continue
            grouped[size].append(
                {
                    "name": raw_name,
                    "source_file": str(path),
                    "N": int(data["n_params_non_embedding"]),
                    "mean_nll_nats": float(data["mean_nll_nats"]),
                    "perplexity": float(data["perplexity"]) if "perplexity" in data else None,
                    "bits_per_byte": (
                        float(data["bits_per_byte"]) if "bits_per_byte" in data else None
                    ),
                }
            )

    for filename, size in (("gpt_l.json", "L"), ("gpt_xl.json", "XL")):
        path = results_path / filename
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        grouped[size].append(
            {
                "name": str(data.get("name", path.stem)),
                "source_file": str(path),
                "N": int(data["n_params_non_embedding"]),
                "mean_nll_nats": float(data["mean_nll_nats"]),
                "perplexity": float(data["perplexity"]) if "perplexity" in data else None,
                "bits_per_byte": (
                    float(data["bits_per_byte"]) if "bits_per_byte" in data else None
                ),
            }
        )

    return {size: records for size, records in grouped.items() if records}


def write_points_csv(points: list[dict[str, Any]], out_csv: Path | str) -> Path:
    """Write aggregated scaling points table to CSV."""
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(POINT_COLUMNS)
        for row in points:
            writer.writerow(
                [
                    row["size"],
                    row["n_seeds"],
                    row["N"],
                    row["mean_nll"],
                    "" if row["std_nll"] is None else row["std_nll"],
                ]
            )
    return csv_path


def load_points(
    results_dir: Path | str,
    *,
    out_csv: Path | str | None = None,
    write_csv: bool = True,
) -> list[dict[str, Any]]:
    """Aggregate per-size scaling points (N, mean_nll, std_nll) and save scaling_points.csv."""
    results_path = Path(results_dir)
    by_seed = load_points_by_seed(results_path)

    points: list[dict[str, Any]] = []
    for size in SIZE_ORDER:
        records = by_seed.get(size)
        if not records:
            continue
        n_seeds = len(records)
        n_values = {r["N"] for r in records}
        if len(n_values) > 1:
            raise ValueError(
                f"Inconsistent n_params_non_embedding for size {size}: {sorted(n_values)}"
            )
        n_params = records[0]["N"]
        nlls = np.array([r["mean_nll_nats"] for r in records], dtype=float)
        mean_nll = float(np.mean(nlls))
        std_nll = float(np.std(nlls, ddof=1)) if n_seeds > 1 else None

        points.append(
            {
                "size": size,
                "n_seeds": n_seeds,
                "N": n_params,
                "mean_nll": mean_nll,
                "std_nll": std_nll,
            }
        )

    if write_csv:
        target_csv = Path(out_csv) if out_csv is not None else results_path / "scaling_points.csv"
        write_points_csv(points, target_csv)

    return points


def _ols_log_line(log_x: np.ndarray, log_y: np.ndarray) -> tuple[float, float]:
    """Closed-form OLS for log_y = intercept + slope * log_x."""
    x_mean = float(np.mean(log_x))
    y_mean = float(np.mean(log_y))
    dx = log_x - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        raise ValueError("N values must contain at least two distinct positive sizes.")
    slope = float(np.dot(dx, log_y - y_mean) / denom)
    intercept = y_mean - slope * x_mean
    return slope, intercept


def fit_power_law(N: np.ndarray | list[float], y: np.ndarray | list[float]) -> dict[str, float]:
    """Fit y = a * N^(-b) via linear regression on (log N, log y)."""
    n_arr = np.asarray(N, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if n_arr.shape != y_arr.shape or n_arr.ndim != 1 or n_arr.size < 2:
        raise ValueError("N and y must be 1D arrays of the same length >= 2.")
    if np.any(n_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("N and y must be strictly positive for log-log power-law fit.")

    log_n = np.log(n_arr)
    log_y = np.log(y_arr)
    slope, intercept = _ols_log_line(log_n, log_y)

    b = -slope
    a = float(np.exp(intercept))
    y_pred = a * np.power(n_arr, -b)
    sse = float(np.sum((y_arr - y_pred) ** 2))
    rmse = float(np.sqrt(sse / y_arr.size))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r2 = 1.0 - (sse / ss_tot) if ss_tot > 0.0 else 1.0

    return {
        "a": a,
        "b": float(b),
        "sse": sse,
        "rmse": rmse,
        "r2": float(r2),
    }


def _eval_offset_grid(
    n_arr: np.ndarray,
    y_arr: np.ndarray,
    log_n: np.ndarray,
    dx: np.ndarray,
    denom: float,
    x_mean: float,
    c_grid: np.ndarray,
) -> tuple[float, float, float, float]:
    """Vectorized grid search over c for y = a * N^(-b) + c minimizing SSE in y-space."""
    # diff shape: (G, K) where G = len(c_grid), K = len(y_arr)
    diff = y_arr[None, :] - c_grid[:, None]
    log_diff = np.log(diff)
    y_means = np.mean(log_diff, axis=1)
    slopes = np.dot(log_diff - y_means[:, None], dx) / denom
    intercepts = y_means - slopes * x_mean

    b_vals = -slopes
    a_vals = np.exp(intercepts)
    preds = a_vals[:, None] * np.exp(slopes[:, None] * log_n[None, :]) + c_grid[:, None]
    sses = np.sum((y_arr[None, :] - preds) ** 2, axis=1)

    best_idx = int(np.argmin(sses))
    return (
        float(a_vals[best_idx]),
        float(b_vals[best_idx]),
        float(c_grid[best_idx]),
        float(sses[best_idx]),
    )


def fit_power_law_offset(
    N: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    n_grid: int = 2000,
) -> dict[str, float]:
    """Fit y = a * N^(-b) + c by grid-searching c in [0, min(y)) and OLS on log(y - c)."""
    n_arr = np.asarray(N, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if n_arr.shape != y_arr.shape or n_arr.ndim != 1 or n_arr.size < 2:
        raise ValueError("N and y must be 1D arrays of the same length >= 2.")
    if np.any(n_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("N and y must be strictly positive.")

    log_n = np.log(n_arr)
    x_mean = float(np.mean(log_n))
    dx = log_n - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 0.0:
        raise ValueError("N values must contain at least two distinct positive sizes.")

    y_min = float(np.min(y_arr))
    c_max = y_min * (1.0 - 1e-6)
    coarse_grid = np.linspace(0.0, c_max, max(n_grid, 10))
    a, b, c_best, sse = _eval_offset_grid(n_arr, y_arr, log_n, dx, denom, x_mean, coarse_grid)

    # Local refinement around best coarse c for high accuracy
    step = c_max / max(len(coarse_grid) - 1, 1)
    lo = max(0.0, c_best - step)
    hi = min(c_max, c_best + step)
    fine_grid = np.linspace(lo, hi, 200)
    a2, b2, c2, sse2 = _eval_offset_grid(n_arr, y_arr, log_n, dx, denom, x_mean, fine_grid)
    if sse2 < sse:
        a, b, c_best, sse = a2, b2, c2, sse2

    rmse = float(np.sqrt(sse / y_arr.size))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r2 = 1.0 - (sse / ss_tot) if ss_tot > 0.0 else 1.0

    return {
        "a": a,
        "b": b,
        "c": c_best,
        "sse": sse,
        "rmse": rmse,
        "r2": float(r2),
    }


def bootstrap_exponent(
    points_by_seed: dict[str, list[dict[str, Any]]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Bootstrap power-law exponent b by resampling seeds with replacement for XS, S, M.

    L and XL are held fixed (single seed). Returns 2.5%-97.5% percentile CI for b.
    """
    if n_boot <= 0:
        raise ValueError("n_boot must be positive.")

    ordered_sizes = [size for size in SIZE_ORDER if points_by_seed.get(size)]
    if len(ordered_sizes) < 2:
        raise ValueError("At least two model sizes are required for bootstrap.")

    n_arr = np.array([points_by_seed[s][0]["N"] for s in ordered_sizes], dtype=float)
    seed_y_arrays: list[np.ndarray] = []
    resample_flags: list[bool] = []
    for size in ordered_sizes:
        records = points_by_seed[size]
        ys = np.array(
            [float(r.get("mean_nll_nats", r.get("mean_nll"))) for r in records],
            dtype=float,
        )
        seed_y_arrays.append(ys)
        resample_flags.append(size in ("XS", "S", "M") and ys.size > 1)

    rng = np.random.default_rng(seed)
    b_samples = np.empty(n_boot, dtype=float)
    y_boot = np.empty(len(ordered_sizes), dtype=float)

    for i in range(n_boot):
        for j, (ys, should_resample) in enumerate(zip(seed_y_arrays, resample_flags)):
            if should_resample:
                idx = rng.integers(0, ys.size, size=ys.size)
                y_boot[j] = float(np.mean(ys[idx]))
            else:
                y_boot[j] = float(np.mean(ys))
        b_samples[i] = fit_power_law(n_arr, y_boot)["b"]

    ci_low, ci_high = np.percentile(b_samples, [2.5, 97.5])
    return {
        "b_mean": float(np.mean(b_samples)),
        "b_std": float(np.std(b_samples, ddof=1)) if n_boot > 1 else 0.0,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
