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
