"""Unit tests for scaling_fit.py."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.scaling import scaling_fit as sf


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_fake_scaling_results(tmp_path: Path) -> Path:
    res_dir = tmp_path / "results"
    scaling_dir = res_dir / "scaling"
    scaling_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("xs", 1_000_000, [(42, 5.40), (43, 5.44), (44, 5.36)]),
        ("s", 3_000_000, [(42, 5.10), (43, 5.12), (44, 5.08)]),
        ("m", 6_000_000, [(42, 4.90), (43, 4.93), (44, 4.87)]),
    ]
    for size, n_params, seed_nlls in configs:
        for seed, nll in seed_nlls:
            name = f"{size}_seed{seed}"
            _write_json(
                scaling_dir / f"{name}.json",
                {
                    "name": name,
                    "n_params_non_embedding": n_params,
                    "mean_nll_nats": nll,
                    "perplexity": math.exp(nll),
                    "bits_per_byte": nll / math.log(2) * 0.2,
                },
            )

    _write_json(
        res_dir / "gpt_l.json",
        {
            "name": "gpt_l",
            "n_params_non_embedding": 10_647_552,
            "mean_nll_nats": 4.72,
            "perplexity": math.exp(4.72),
            "bits_per_byte": 1.408,
        },
    )
    _write_json(
        res_dir / "gpt_xl.json",
        {
            "name": "gpt_xl",
            "n_params_non_embedding": 18_915_328,
            "mean_nll_nats": 4.59,
            "perplexity": math.exp(4.59),
            "bits_per_byte": 1.370,
        },
    )
    return res_dir


def test_load_points_five_sizes_and_csv(tmp_path: Path) -> None:
    res_dir = _make_fake_scaling_results(tmp_path)
    points = sf.load_points(res_dir)

    assert len(points) == 5
    assert [p["size"] for p in points] == ["XS", "S", "M", "L", "XL"]
    assert [p["n_seeds"] for p in points] == [3, 3, 3, 1, 1]
    assert [p["N"] for p in points] == [
        1_000_000,
        3_000_000,
        6_000_000,
        10_647_552,
        18_915_328,
    ]

    # Check mean and sample std for XS ([5.40, 5.44, 5.36] -> mean=5.40, std=0.04)
    assert math.isclose(points[0]["mean_nll"], 5.40, rel_tol=0, abs_tol=1e-9)
    assert points[0]["std_nll"] is not None
    assert math.isclose(points[0]["std_nll"], 0.04, rel_tol=0, abs_tol=1e-9)

    # Single-seed sizes L and XL have std_nll = None
    assert points[3]["std_nll"] is None
    assert points[4]["std_nll"] is None

    # CSV file is written with 5 data rows
    csv_path = res_dir / "scaling_points.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["size", "n_seeds", "N", "mean_nll", "std_nll"]
    assert len(rows) == 6
    assert rows[4][4] == ""
    assert rows[5][4] == ""


def test_fit_power_law_exact() -> None:
    n_vals = [1e6, 3e6, 6e6, 10.6e6, 18.9e6]
    a_true = 120.0
    b_true = 0.22
    y_vals = [a_true * (n ** (-b_true)) for n in n_vals]

    fit = sf.fit_power_law(n_vals, y_vals)
    assert math.isclose(fit["b"], b_true, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(fit["a"], a_true, rel_tol=1e-9, abs_tol=1e-9)
    assert fit["sse"] < 1e-18


def test_fit_power_law_offset_synthetic_noiseless() -> None:
    n_vals = [1e6, 3e6, 6e6, 10.6e6, 18.9e6]
    scale = 100.0
    b_true = 0.25
    c_true = 2.0
    y_vals = [0.9 * (n ** (-b_true)) * scale + c_true for n in n_vals]

    fit = sf.fit_power_law_offset(n_vals, y_vals)
    assert abs(fit["b"] - b_true) <= 0.05
    assert abs(fit["c"] - c_true) <= 0.2
    assert 0.0 <= fit["c"] < min(y_vals)
    assert fit["sse"] < 1e-6


def test_bootstrap_exponent_reproducible(tmp_path: Path) -> None:
    res_dir = _make_fake_scaling_results(tmp_path)
    by_seed = sf.load_points_by_seed(res_dir)

    boot1 = sf.bootstrap_exponent(by_seed, n_boot=500, seed=42)
    boot2 = sf.bootstrap_exponent(by_seed, n_boot=500, seed=42)
    boot_diff = sf.bootstrap_exponent(by_seed, n_boot=500, seed=7)

    assert boot1 == boot2
    assert boot1["ci_low"] < boot1["b_mean"] < boot1["ci_high"]
    assert boot1["n_boot"] == 500
    assert boot1["seed"] == 42
    # Different RNG seed should produce slightly different bootstrap estimates
    assert boot1["b_mean"] != boot_diff["b_mean"]


def _make_fake_runs(tmp_path: Path) -> Path:
    runs_dir = tmp_path / "runs"

    def write_metrics(run_path: Path, base_loss: float) -> None:
        run_path.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"step": 100, "train_loss": base_loss + 0.5}),
            json.dumps({"step": 250, "val_loss": base_loss + 0.3, "train_loss": base_loss + 0.35}),
            json.dumps({"step": 500, "val_loss": base_loss, "train_loss": base_loss + 0.05}),
        ]
        (run_path / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for size, base in (("xs", 5.4), ("s", 5.1), ("m", 4.9)):
        for idx, seed in enumerate((42, 43, 44)):
            write_metrics(runs_dir / "scaling" / f"{size}_seed{seed}", base + idx * 0.02)

    write_metrics(runs_dir / "gpt_l", 4.72)
    write_metrics(runs_dir / "gpt_xl_dataset_10001_f49b08c7_01", 4.59)
    # Distractor ablation run should be ignored
    write_metrics(runs_dir / "gpt_l_ablation_rope_f49b08c7_01", 9.99)
    return runs_dir


def test_cli_generates_figures_and_json_with_warning(tmp_path: Path, capsys) -> None:
    res_dir = _make_fake_scaling_results(tmp_path)
    runs_dir = _make_fake_runs(tmp_path)
    out_json = tmp_path / "out" / "scaling_fit.json"
    figs_dir = tmp_path / "figs"

    rc = sf.main(
        [
            "--results-dir",
            str(res_dir),
            "--runs-dir",
            str(runs_dir),
            "--out-json",
            str(out_json),
            "--figs-dir",
            str(figs_dir),
            "--n-boot",
            "200",
            "--seed",
            "0",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    assert sf.DESCRIPTIVE_WARNING in captured.err

    # Both figures saved in PNG and PDF formats
    for fname in (
        "scaling_loglog.png",
        "scaling_loglog.pdf",
        "val_curves.png",
        "val_curves.pdf",
    ):
        fig_path = figs_dir / fname
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0

    # JSON contains all expected keys and descriptive warning
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    for key in ("warning", "points", "power_law", "power_law_offset", "bootstrap", "figures"):
        assert key in data
    assert data["warning"] == sf.DESCRIPTIVE_WARNING
    assert len(data["points"]) == 5
    assert set(data["power_law"].keys()) >= {"a", "b", "sse", "rmse", "r2"}
    assert set(data["power_law_offset"].keys()) >= {"a", "b", "c", "sse", "rmse", "r2"}
    assert set(data["bootstrap"].keys()) >= {"b_mean", "b_std", "ci_low", "ci_high", "n_boot", "seed"}

    # Verify ablation run was excluded from val curves
    loaded_curves = sf.load_val_curves(runs_dir)
    assert set(loaded_curves.keys()) == {"XS", "S", "M", "L", "XL"}
    assert len(loaded_curves["L"]) == 1
    assert loaded_curves["L"][0][0] == "gpt_l"
