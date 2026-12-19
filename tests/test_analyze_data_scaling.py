import csv
import json
import math
from pathlib import Path

import pytest

from scripts.scaling.analyze_data_scaling import (
    TOKEN_BUDGET,
    analyze_data_scaling,
    compute_local_slope,
    moving_average,
    plot_data_gap,
    plot_data_scaling,
    summarize_metrics,
    write_outputs,
)


def _write_eval_json(
    path: Path,
    mean_nll: float,
    ppl: float,
    bpb: float,
    train_tokens: int | None = None,
) -> None:
    payload = {
        "mean_nll_nats": mean_nll,
        "perplexity": ppl,
        "bits_per_byte": bpb,
    }
    if train_tokens is not None:
        payload["train_tokens"] = train_tokens
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_metrics_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r) for r in rows) + "\n"
    path.write_text(content, encoding="utf-8")


def test_epoch_slope_gap_and_outputs_on_synthetic_data(tmp_path: Path):
    res_dir = tmp_path / "results" / "data_scaling"
    full_path = tmp_path / "results" / "gpt_l.json"

    _write_eval_json(res_dir / "gpt_l_10.json", mean_nll=5.0, ppl=148.41, bpb=1.50, train_tokens=2_000_000)
    _write_eval_json(res_dir / "gpt_l_30.json", mean_nll=4.8, ppl=121.51, bpb=1.44, train_tokens=6_000_000)
    _write_eval_json(full_path, mean_nll=4.7, ppl=109.95, bpb=1.41)

    m10 = tmp_path / "m10.jsonl"
    m30 = tmp_path / "m30.jsonl"
    m100 = tmp_path / "m100.jsonl"

    _write_metrics_jsonl(
        m10,
        [
            {"step": 2290, "train_loss": 9.99},  # excluded (< 2300)
            {"step": 2300, "train_loss": 4.20},
            {"step": 2400, "train_loss": 4.40},
            {"step": 2500, "train_loss": 4.30, "val_loss": 5.10},
        ],
    )
    _write_metrics_jsonl(
        m30,
        [
            {"step": 2300, "train_loss": 4.50},
            {"step": 2500, "train_loss": 4.60, "val_loss": 4.85},
        ],
    )
    _write_metrics_jsonl(
        m100,
        [
            {"step": 2300, "train_loss": 4.65},
            {"step": 2500, "train_loss": 4.75, "val_loss": 4.80},
        ],
    )

    summary = analyze_data_scaling(
        results_dir=res_dir,
        full_result_path=full_path,
        metrics_10=m10,
        metrics_30=m30,
        metrics_full=m100,
        full_train_tokens=20_000_000,
    )

    assert summary["order_violated"] is False
    assert len(summary["caveats"]) >= 6
    assert any("val.bin khó hơn dữ liệu train" in c for c in summary["caveats"])

    p10, p30, p100 = summary["points"]
    # Epochs
    assert p10["epochs"] == pytest.approx(TOKEN_BUDGET / 2_000_000)
    assert p30["epochs"] == pytest.approx(TOKEN_BUDGET / 6_000_000)
    assert p100["epochs"] == pytest.approx(TOKEN_BUDGET / 20_000_000)

    # Gap = final_val_loss - mean(train_loss for step >= 2300)
    assert p10["tail_train_loss_mean"] == pytest.approx((4.20 + 4.40 + 4.30) / 3.0)
    assert p10["final_val_loss"] == pytest.approx(5.10)
    assert p10["generalization_gap"] == pytest.approx(5.10 - 4.30)

    assert p30["tail_train_loss_mean"] == pytest.approx(4.55)
    assert p30["generalization_gap"] == pytest.approx(4.85 - 4.55)

    assert p100["tail_train_loss_mean"] == pytest.approx(4.70)
    assert p100["generalization_gap"] == pytest.approx(4.80 - 4.70)

    # gap_excess_vs_full = gap - gap(100%)
    gap_100 = 4.80 - 4.70
    assert p10["gap_excess_vs_full"] == pytest.approx((5.10 - 4.30) - gap_100)
    assert p30["gap_excess_vs_full"] == pytest.approx((4.85 - 4.55) - gap_100)
    assert p100["gap_excess_vs_full"] == pytest.approx(0.0)

    # Local slopes
    s_10_30, s_30_100 = summary["local_slopes"]
    assert s_10_30["slope_nll_per_ln_tokens"] == pytest.approx((4.8 - 5.0) / math.log(6_000_000 / 2_000_000))
    assert s_30_100["slope_nll_per_ln_tokens"] == pytest.approx((4.7 - 4.8) / math.log(20_000_000 / 6_000_000))
    assert compute_local_slope(5.0, 2, 4.8, 6) == pytest.approx(-0.2 / math.log(3.0))

    # Write CSV & JSON
    out_csv = tmp_path / "out.csv"
    out_json = tmp_path / "out.json"
    write_outputs(summary, out_csv=out_csv, out_json=out_json)
    assert json.loads(out_json.read_text(encoding="utf-8")) == summary
    with out_csv.open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert [r["level"] for r in rows] == ["10%", "30%", "100%"]


def test_missing_metrics_full_produces_null_without_crash(tmp_path: Path):
    res_dir = tmp_path / "results" / "data_scaling"
    full_path = tmp_path / "results" / "gpt_l.json"

    _write_eval_json(res_dir / "gpt_l_10.json", mean_nll=4.9, ppl=134.29, bpb=1.46, train_tokens=2_000_000)
    _write_eval_json(res_dir / "gpt_l_30.json", mean_nll=4.8, ppl=121.51, bpb=1.43, train_tokens=6_000_000)
    _write_eval_json(full_path, mean_nll=4.7, ppl=109.95, bpb=1.40)

    m10 = tmp_path / "m10.jsonl"
    m30 = tmp_path / "m30.jsonl"
    _write_metrics_jsonl(m10, [{"step": 2500, "train_loss": 4.3, "val_loss": 5.0}])
    _write_metrics_jsonl(m30, [{"step": 2500, "train_loss": 4.6, "val_loss": 4.9}])

    # Pass both None and a non-existent path to verify graceful null handling.
    for missing in (None, tmp_path / "does_not_exist.jsonl"):
        summary = analyze_data_scaling(
            results_dir=res_dir,
            full_result_path=full_path,
            metrics_10=m10,
            metrics_30=m30,
            metrics_full=missing,
            full_train_tokens=20_000_000,
        )
        p100 = summary["points"][2]
        assert p100["final_val_loss"] is None
        assert p100["tail_train_loss_mean"] is None
        assert p100["generalization_gap"] is None
        assert all(p["gap_excess_vs_full"] is None for p in summary["points"])
        assert summary["metrics_sources"]["100%"] is None

        out_csv = tmp_path / "missing.csv"
        out_json = tmp_path / "missing.json"
        write_outputs(summary, out_csv=out_csv, out_json=out_json)
        with out_csv.open("r", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[2]["final_val_loss"] == ""
        assert rows[2]["tail_train_loss_mean"] == ""
        assert rows[2]["generalization_gap"] == ""


def test_detects_order_violation(tmp_path: Path):
    res_dir = tmp_path / "results" / "data_scaling"
    full_path = tmp_path / "results" / "gpt_l.json"

    # Violates NLL(10%) > NLL(30%) > NLL(100%) because NLL(30%) > NLL(10%).
    _write_eval_json(res_dir / "gpt_l_10.json", mean_nll=4.75, ppl=115.58, bpb=1.42, train_tokens=2_000_000)
    _write_eval_json(res_dir / "gpt_l_30.json", mean_nll=4.80, ppl=121.51, bpb=1.44, train_tokens=6_000_000)
    _write_eval_json(full_path, mean_nll=4.70, ppl=109.95, bpb=1.40)

    summary = analyze_data_scaling(
        results_dir=res_dir,
        full_result_path=full_path,
        metrics_10=None,
        metrics_30=None,
        metrics_full=None,
        full_train_tokens=20_000_000,
    )
    assert summary["order_violated"] is True


def test_summarize_metrics_handles_missing():
    res = summarize_metrics(None)
    assert res == {
        "final_val_loss": None,
        "tail_train_loss_mean": None,
        "generalization_gap": None,
    }


def test_plotting_functions_create_png_and_pdf_with_synthetic_data(tmp_path: Path):
    res_dir = tmp_path / "results" / "data_scaling"
    full_path = tmp_path / "results" / "gpt_l.json"

    _write_eval_json(res_dir / "gpt_l_10.json", mean_nll=4.87, ppl=130.0, bpb=1.45, train_tokens=2_400_000)
    _write_eval_json(res_dir / "gpt_l_30.json", mean_nll=4.77, ppl=118.0, bpb=1.42, train_tokens=6_900_000)
    _write_eval_json(full_path, mean_nll=4.72, ppl=112.0, bpb=1.41)

    m10 = tmp_path / "m10.jsonl"
    m30 = tmp_path / "m30.jsonl"
    rows_10 = [
        {"step": s, "train_loss": 5.5 - 0.0005 * s, **({"val_loss": 5.6 - 0.0002 * s} if s % 250 == 0 else {})}
        for s in range(10, 2501, 50)
    ]
    rows_30 = [
        {"step": s, "train_loss": 5.5 - 0.0004 * s, **({"val_loss": 5.5 - 0.00025 * s} if s % 250 == 0 else {})}
        for s in range(10, 2501, 50)
    ]
    _write_metrics_jsonl(m10, rows_10)
    _write_metrics_jsonl(m30, rows_30)

    summary = analyze_data_scaling(
        results_dir=res_dir,
        full_result_path=full_path,
        metrics_10=m10,
        metrics_30=m30,
        metrics_full=None,
        full_train_tokens=23_500_000,
    )

    figs_dir = tmp_path / "figs"
    png_s, pdf_s = plot_data_scaling(summary, figs_dir=figs_dir)
    png_g, pdf_g = plot_data_gap({"10%": m10, "30%": m30, "100%": None}, figs_dir=figs_dir)

    for p in (png_s, pdf_s, png_g, pdf_g):
        assert p.exists()
        assert p.stat().st_size > 0

    assert moving_average([1.0, 2.0, 3.0, 4.0], window=2) == pytest.approx([1.0, 1.5, 2.5, 3.5])
