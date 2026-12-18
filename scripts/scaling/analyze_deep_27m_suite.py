"""
Tổng hợp kết quả, khớp Scaling Law và vẽ biểu đồ cho bộ thí nghiệm thống nhất GPT-Deep-27M:
  1. Baselines + Model Scaling (Bigram CPU, LSTM 2x640, GPT XS 2x128 -> S 4x192 -> M 6x256 -> L 6x384 -> Deep-27M 12x384)
  2. Data Scaling              (10%, 30%, 100% cùng ngân sách 163.84M tokens)
  3. Pretrain Ablation         (Deep-27M vs Learned Pos, Dropout 0.1, GPT-XL 6x512)
  4. Token Scaling             (Deep-27M 5k steps = 163.84M tokens vs Deep-27M 30k steps = 983.04M tokens)
  5. SFT Replay Ablation       (Pretrain 30k vs SFT 0% Replay vs SFT 18% Replay + opt_steps)

Xuất:
  - results/deep_27m_suite/summary.json
  - results/deep_27m_suite/summary.md
  - results/deep_27m_suite/tables.tex
  - figs/deep_27m_model_scaling.{pdf,png}
  - figs/deep_27m_data_scaling.{pdf,png}
  - figs/deep_27m_ablation.{pdf,png}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.scaling.scaling_fit import fit_power_law, fit_power_law_offset


MODEL_SCALING_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("bigram", "Bigram Add-k", "N-gram (n=2, CPU)", False),
    ("baseline_lstm", "LSTM (2x640)", "2L / 640d / Drop 0.3", False),
    ("scale_xs", "GPT-XS (2x128)", "2L / 128d / 4H / RoPE", True),
    ("scale_s", "GPT-S (4x192)", "4L / 192d / 6H / RoPE", True),
    ("scale_m", "GPT-M (6x256)", "6L / 256d / 8H / RoPE", True),
    ("scale_l", "GPT-L (6x384)", "6L / 384d / 6H / RoPE", True),
    ("scale_27m", "Deep-27M (12x384)", "12L / 384d / 6H / RoPE", True),
)

DATA_SCALING_SPECS: tuple[tuple[str, str, float], ...] = (
    ("data_10", "10%", 0.10),
    ("data_30", "30%", 0.30),
    ("scale_27m", "100%", 1.00),
)

ABLATION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("scale_27m", "Deep-27M (Anchor)", "12L x 384, RoPE, Drop=0.0"),
    ("abl_learned_pos", "Learned Positional", "12L x 384, Learned, Drop=0.0"),
    ("abl_dropout_01", "Dropout 0.1", "12L x 384, RoPE, Drop=0.1"),
    ("abl_wide_6x512", "GPT-XL (6x512)", "6L x 512, 8H, RoPE, Drop=0.0"),
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize_training_log(metrics_path: Path) -> dict[str, Any]:
    """Trích tokens_seen cuối, elapsed_h, final_val_loss và tail_train_loss (10% bước cuối)."""
    rows = _read_jsonl(metrics_path)
    if not rows:
        return {
            "last_step": None,
            "tokens_seen": None,
            "elapsed_h": None,
            "final_val_loss": None,
            "final_val_ppl": None,
            "tail_train_loss": None,
            "generalization_gap": None,
        }
    max_step = max(int(r.get("step", 0)) for r in rows)
    tokens_seen = max((int(r["tokens_seen"]) for r in rows if r.get("tokens_seen") is not None), default=None)
    elapsed_vals = [float(r["elapsed_h"]) for r in rows if r.get("elapsed_h") is not None]
    elapsed_h = max(elapsed_vals) if elapsed_vals else None

    val_rows = [r for r in rows if r.get("val_loss") is not None]
    final_val_loss = None
    final_val_ppl = None
    if val_rows:
        last_val = max(val_rows, key=lambda r: int(r.get("step", 0)))
        final_val_loss = float(last_val["val_loss"])
        if last_val.get("val_ppl") is not None:
            final_val_ppl = float(last_val["val_ppl"])

    tail_cutoff = int(max_step * 0.9)
    tail_losses = [
        float(r["train_loss"])
        for r in rows
        if r.get("train_loss") is not None and int(r.get("step", 0)) >= tail_cutoff
    ]
    tail_train_loss = float(np.mean(tail_losses)) if tail_losses else None
    gap = (
        float(final_val_loss - tail_train_loss)
        if final_val_loss is not None and tail_train_loss is not None
        else None
    )
    return {
        "last_step": max_step,
        "tokens_seen": tokens_seen,
        "elapsed_h": elapsed_h,
        "final_val_loss": final_val_loss,
        "final_val_ppl": final_val_ppl,
        "tail_train_loss": tail_train_loss,
        "generalization_gap": gap,
    }


def _collect_run_metrics(name: str, runs_dir: Path, results_dir: Path) -> dict[str, Any]:
    wiki = _read_json(results_dir / f"{name}_test_wiki.json") or {}
    mixed = _read_json(results_dir / f"{name}_test_mixed.json") or {}
    log_summary = summarize_training_log(runs_dir / name / "metrics.jsonl")
    ref = wiki if wiki else mixed
    out = {
        "name": name,
        "n_params": ref.get("n_params"),
        "n_params_non_embedding": ref.get("n_params_non_embedding"),
        "wiki_nll": wiki.get("mean_nll_nats"),
        "wiki_ppl": wiki.get("perplexity"),
        "wiki_bpb": wiki.get("bits_per_byte"),
        "mixed_nll": mixed.get("mean_nll_nats"),
        "mixed_ppl": mixed.get("perplexity"),
        "mixed_bpb": mixed.get("bits_per_byte"),
        **log_summary,
    }
    if name == "bigram" and ref:
        out["best_k"] = ref.get("best_k")
        out["val_ppl"] = ref.get("val_perplexity")
        if out["elapsed_h"] is None and ref.get("train_seconds") is not None:
            out["elapsed_h"] = round(float(ref["train_seconds"]) / 3600.0, 5)
    return out


def _safe_fit_scaling(gpt_rows: list[dict[str, Any]], metric_key: str) -> dict[str, Any] | None:
    pts = [
        (float(r["n_params_non_embedding"]), float(r[metric_key]))
        for r in gpt_rows
        if r.get("is_gpt") and r.get("n_params_non_embedding") and r.get(metric_key) is not None
    ]
    if len(pts) < 2:
        return None
    N = [p[0] for p in pts]
    y = [p[1] for p in pts]
    out: dict[str, Any] = {"n_points": len(pts)}
    try:
        out["power_law"] = fit_power_law(N, y)
    except Exception as exc:
        out["power_law_error"] = str(exc)
    if len(pts) >= 4:
        try:
            out["power_law_offset"] = fit_power_law_offset(N, y)
        except Exception as exc:
            out["power_law_offset_error"] = str(exc)
    return out


def _resolve_subset_metadata(data_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {
        "data_10": {"tokens": None, "wiki_ratio": None},
        "data_30": {"tokens": None, "wiki_ratio": None},
        "scale_27m": {"tokens": None, "wiki_ratio": None},
    }
    corpus_manifest = _read_json(data_dir / "manifest.json")
    if corpus_manifest:
        train_sp = corpus_manifest.get("splits", {}).get("train", {})
        if train_sp.get("tokens") is not None:
            meta["scale_27m"]["tokens"] = int(train_sp["tokens"])
        if train_sp.get("wiki_docs") is not None and train_sp.get("documents"):
            meta["scale_27m"]["wiki_ratio"] = float(train_sp["wiki_docs"]) / float(train_sp["documents"])

    sub_manifest = _read_json(data_dir / "subsets" / "manifest.json")
    if sub_manifest:
        subsets = sub_manifest.get("subsets", {})
        for key, target in (("train_10", "data_10"), ("train_30", "data_30")):
            info = subsets.get(key, {})
            if info.get("tokens") is not None:
                meta[target]["tokens"] = int(info["tokens"])
            if info.get("wiki_ratio") is not None:
                meta[target]["wiki_ratio"] = float(info["wiki_ratio"])
        if meta["scale_27m"]["tokens"] is None and sub_manifest.get("source_tokens") is not None:
            meta["scale_27m"]["tokens"] = int(sub_manifest["source_tokens"])
        if meta["scale_27m"]["wiki_ratio"] is None and sub_manifest.get("source_wiki_ratio") is not None:
            meta["scale_27m"]["wiki_ratio"] = float(sub_manifest["source_wiki_ratio"])
    return meta


def _summarize_sft_run(sft_dir: Path, test_metrics_file: str = "sft_test_metrics_wiki.json") -> dict[str, Any]:
    test_metrics = _read_json(sft_dir / test_metrics_file) or {}
    sft_rows = _read_jsonl(sft_dir / "sft_metrics.jsonl")
    last_sft = sft_rows[-1] if sft_rows else {}
    return {
        "dir": str(sft_dir).replace("\\", "/"),
        "wiki_nll": test_metrics.get("mean_nll_nats"),
        "wiki_ppl": test_metrics.get("perplexity"),
        "wiki_bpb": test_metrics.get("bits_per_byte"),
        "final_sft_val_ppl": last_sft.get("val_ppl"),
        "final_sft_val_loss": last_sft.get("val_nll") if last_sft.get("val_nll") is not None else last_sft.get("val_loss"),
        "opt_steps": last_sft.get("opt_steps"),
        "train_qa": last_sft.get("train_qa"),
        "replay_samples": last_sft.get("replay_samples"),
        "epochs_logged": len(sft_rows),
    }


def _fmt_num(val: float | int | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_int(val: float | int | None) -> str:
    if val is None:
        return "—"
    return f"{int(val):,}"


def _fmt_int_m(val: float | int | None) -> str:
    if val is None:
        return "—"
    return f"{val / 1e6:.2f}M"


def _fmt_delta(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "—"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}"


def collect_suite_summary(
    runs_dir: Path,
    results_dir: Path,
    data_dir: Path,
    baseline_run_dir: Path,
) -> dict[str, Any]:
    # 1. Baselines + Model scaling (power law khớp trên 5 GPT)
    model_rows: list[dict[str, Any]] = []
    for name, label, arch, is_gpt in MODEL_SCALING_SPECS:
        row = _collect_run_metrics(name, runs_dir, results_dir)
        row["label"] = label
        row["arch"] = arch
        row["is_gpt"] = is_gpt
        model_rows.append(row)

    # 2. Data scaling (10%, 30%, 100%)
    sub_meta = _resolve_subset_metadata(data_dir)
    data_rows: list[dict[str, Any]] = []
    for name, level_label, frac in DATA_SCALING_SPECS:
        row = _collect_run_metrics(name, runs_dir, results_dir)
        train_tokens = sub_meta[name]["tokens"]
        epochs = (
            float(row["tokens_seen"]) / float(train_tokens)
            if row.get("tokens_seen") and train_tokens
            else None
        )
        row["level"] = level_label
        row["fraction"] = frac
        row["train_tokens"] = train_tokens
        row["wiki_ratio"] = sub_meta[name]["wiki_ratio"]
        row["epochs"] = epochs
        data_rows.append(row)

    # 3. Pretrain ablation (Anchor: scale_27m)
    anchor = _collect_run_metrics("scale_27m", runs_dir, results_dir)
    ablation_rows: list[dict[str, Any]] = []
    for name, label, spec in ABLATION_SPECS:
        row = _collect_run_metrics(name, runs_dir, results_dir)
        row["label"] = label
        row["spec"] = spec
        row["delta_wiki_nll"] = (
            float(row["wiki_nll"] - anchor["wiki_nll"])
            if row.get("wiki_nll") is not None and anchor.get("wiki_nll") is not None
            else None
        )
        row["delta_wiki_ppl"] = (
            float(row["wiki_ppl"] - anchor["wiki_ppl"])
            if row.get("wiki_ppl") is not None and anchor.get("wiki_ppl") is not None
            else None
        )
        row["delta_mixed_nll"] = (
            float(row["mixed_nll"] - anchor["mixed_nll"])
            if row.get("mixed_nll") is not None and anchor.get("mixed_nll") is not None
            else None
        )
        row["delta_mixed_ppl"] = (
            float(row["mixed_ppl"] - anchor["mixed_ppl"])
            if row.get("mixed_ppl") is not None and anchor.get("mixed_ppl") is not None
            else None
        )
        row["delta_val_loss"] = (
            float(row["final_val_loss"] - anchor["final_val_loss"])
            if row.get("final_val_loss") is not None and anchor.get("final_val_loss") is not None
            else None
        )
        ablation_rows.append(row)

    # 4. Token scaling (5k steps vs 30k steps đã có)
    ref_30k_wiki = _read_json(baseline_run_dir / "test_metrics_wiki.json") or {}
    ref_30k_mixed = _read_json(baseline_run_dir / "test_metrics_mixed.json") or {}
    ref_30k_log = summarize_training_log(baseline_run_dir / "metrics_pretrain.jsonl")
    ref_30k = {
        "name": "gpt_deep_27m_30k",
        "label": "Deep-27M (30k steps)",
        "steps": ref_30k_log.get("last_step") or 30000,
        "n_params": ref_30k_wiki.get("n_params") or ref_30k_mixed.get("n_params"),
        "n_params_non_embedding": ref_30k_wiki.get("n_params_non_embedding")
        or ref_30k_mixed.get("n_params_non_embedding"),
        "wiki_nll": ref_30k_wiki.get("mean_nll_nats"),
        "wiki_ppl": ref_30k_wiki.get("perplexity"),
        "wiki_bpb": ref_30k_wiki.get("bits_per_byte"),
        "mixed_nll": ref_30k_mixed.get("mean_nll_nats"),
        "mixed_ppl": ref_30k_mixed.get("perplexity"),
        "mixed_bpb": ref_30k_mixed.get("bits_per_byte"),
        **ref_30k_log,
    }
    budget_5k = {
        "name": "scale_27m",
        "label": "Deep-27M (5k steps)",
        "steps": anchor.get("last_step") or 5000,
        "n_params": anchor.get("n_params"),
        "n_params_non_embedding": anchor.get("n_params_non_embedding"),
        "wiki_nll": anchor.get("wiki_nll"),
        "wiki_ppl": anchor.get("wiki_ppl"),
        "wiki_bpb": anchor.get("wiki_bpb"),
        "mixed_nll": anchor.get("mixed_nll"),
        "mixed_ppl": anchor.get("mixed_ppl"),
        "mixed_bpb": anchor.get("mixed_bpb"),
        "tokens_seen": anchor.get("tokens_seen"),
        "elapsed_h": anchor.get("elapsed_h"),
        "final_val_loss": anchor.get("final_val_loss"),
        "tail_train_loss": anchor.get("tail_train_loss"),
    }
    token_scaling = {
        "runs": [budget_5k, ref_30k],
        "delta_wiki_ppl": (
            float(ref_30k["wiki_ppl"] - budget_5k["wiki_ppl"])
            if ref_30k.get("wiki_ppl") is not None and budget_5k.get("wiki_ppl") is not None
            else None
        ),
        "delta_mixed_ppl": (
            float(ref_30k["mixed_ppl"] - budget_5k["mixed_ppl"])
            if ref_30k.get("mixed_ppl") is not None and budget_5k.get("mixed_ppl") is not None
            else None
        ),
        "lr_schedule_note": (
            "Bản 5k dùng cosine decay qua 5.000 bước (warmup 500); bản 30k dùng cosine decay qua 30.000 bước (warmup 1.000)."
        ),
    }

    # 5. SFT Replay vs No Replay ablation
    sft_replay = _summarize_sft_run(baseline_run_dir)
    if sft_replay.get("train_qa") is None:
        sft_replay["train_qa"] = 7700
        sft_replay["replay_samples"] = 1386
    sft_no_replay = _summarize_sft_run(runs_dir / "ablation_sft_no_replay")
    pretrain_wiki_ppl = ref_30k.get("wiki_ppl") or anchor.get("wiki_ppl")
    for sft_entry in (sft_replay, sft_no_replay):
        sft_entry["forgetting_delta_wiki_ppl"] = (
            float(sft_entry["wiki_ppl"] - pretrain_wiki_ppl)
            if sft_entry.get("wiki_ppl") is not None and pretrain_wiki_ppl is not None
            else None
        )

    return {
        "model_scaling": {
            "runs": model_rows,
            "fits_wiki": _safe_fit_scaling(model_rows, "wiki_nll"),
            "fits_mixed": _safe_fit_scaling(model_rows, "mixed_nll"),
        },
        "data_scaling": {
            "runs": data_rows,
        },
        "ablation": {
            "anchor": "scale_27m",
            "runs": ablation_rows,
        },
        "token_scaling": token_scaling,
        "sft_ablation": {
            "pretrain_wiki_ppl_ref": pretrain_wiki_ppl,
            "replay_18pct": sft_replay,
            "no_replay_0pct": sft_no_replay,
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = ["# Tổng hợp Bộ Thí Nghiệm Thống Nhất GPT-Deep-27M (5k steps = 163,84M tok)", ""]

    # 1. Baselines + Model scaling
    lines.append("## 1. Baseline & Model Scaling (Bigram, LSTM, GPT XS -> Deep-27M)")
    lines.append("| Mô hình | Kiến trúc | Non-Emb | Tổng TS | Wiki NLL | Wiki PPL | Wiki BPB | Mixed PPL | Mixed BPB |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["model_scaling"]["runs"]:
        lines.append(
            f"| {r['label']} | {r['arch']} | {_fmt_int_m(r['n_params_non_embedding'])} | "
            f"{_fmt_int_m(r['n_params'])} | {_fmt_num(r['wiki_nll'], 4)} | {_fmt_num(r['wiki_ppl'], 2)} | "
            f"{_fmt_num(r['wiki_bpb'], 4)} | {_fmt_num(r['mixed_ppl'], 2)} | {_fmt_num(r['mixed_bpb'], 4)} |"
        )
    for key, title in (("fits_wiki", "Wiki Power-Law (5 GPT)"), ("fits_mixed", "Mixed Power-Law (5 GPT)")):
        fit = summary["model_scaling"].get(key)
        if fit and "power_law" in fit:
            pl = fit["power_law"]
            msg = f"- **{title}** ({fit['n_points']} điểm): $L(N) = {pl['a']:.3f} \\cdot N^{{{pl['b']:.4f}}}$, $R^2 = {pl['r2']:.4f}$"
            if "power_law_offset" in fit:
                off = fit["power_law_offset"]
                msg += f" | Offset: $L(N) = {off['c']:.3f} + {off['a']:.3f} \\cdot N^{{{off['b']:.4f}}}$, $R^2 = {off['r2']:.4f}$"
            lines.append(msg)
    lines.append("")

    # 2. Data scaling
    lines.append("## 2. Data Scaling (10%, 30%, 100% — Ngân sách 163,84M tokens)")
    lines.append("| Mức dữ liệu | Unique Tokens | Wiki Ratio | Epochs | Wiki PPL | Mixed PPL | Final Val Loss | Tail Train Loss | Gap |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["data_scaling"]["runs"]:
        wr = f"{r['wiki_ratio'] * 100:.1f}%" if r.get("wiki_ratio") is not None else "—"
        lines.append(
            f"| {r['level']} | {_fmt_int_m(r['train_tokens'])} | {wr} | {_fmt_num(r['epochs'], 2)} | "
            f"{_fmt_num(r['wiki_ppl'], 2)} | {_fmt_num(r['mixed_ppl'], 2)} | "
            f"{_fmt_num(r['final_val_loss'], 4)} | {_fmt_num(r['tail_train_loss'], 4)} | {_fmt_delta(r['generalization_gap'], 4)} |"
        )
    lines.append("")

    # 3. Ablation
    lines.append("## 3. Pretrain Ablation (Đối chứng: Deep-27M 5k)")
    lines.append("| Biến thể | Wiki PPL | Δ Wiki PPL | Mixed PPL | Δ Mixed PPL | Final Val Loss | Δ Val Loss |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in summary["ablation"]["runs"]:
        lines.append(
            f"| {r['label']} | {_fmt_num(r['wiki_ppl'], 2)} | {_fmt_delta(r['delta_wiki_ppl'], 2)} | "
            f"{_fmt_num(r['mixed_ppl'], 2)} | {_fmt_delta(r['delta_mixed_ppl'], 2)} | "
            f"{_fmt_num(r['final_val_loss'], 4)} | {_fmt_delta(r['delta_val_loss'], 4)} |"
        )
    lines.append("")

    # 4. Token scaling
    ts = summary["token_scaling"]
    lines.append("## 4. Token Scaling (5.000 steps vs 30.000 steps)")
    lines.append("| Ngân sách | Tokens seen | Wiki PPL | Wiki BPB | Mixed PPL | Mixed BPB |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in ts["runs"]:
        lines.append(
            f"| {r['label']} | {_fmt_int_m(r['tokens_seen'])} | {_fmt_num(r['wiki_ppl'], 2)} | "
            f"{_fmt_num(r['wiki_bpb'], 4)} | {_fmt_num(r['mixed_ppl'], 2)} | {_fmt_num(r['mixed_bpb'], 4)} |"
        )
    lines.append(f"- Ghi chú lịch LR: {ts['lr_schedule_note']}")
    lines.append("")

    # 5. SFT Replay vs No Replay
    lines.append("## 5. SFT Catastrophic Forgetting Ablation (0% vs 18% Replay)")
    lines.append("| Cấu hình | Opt Steps | Test Wiki PPL | Test Wiki BPB | Δ Wiki PPL vs Pretrain | SFT Val PPL |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    sft = summary["sft_ablation"]
    for label, entry in (
        ("SFT + 18% Pretrain Replay", sft["replay_18pct"]),
        ("SFT + 0% Replay (No Replay)", sft["no_replay_0pct"]),
    ):
        lines.append(
            f"| {label} | {_fmt_int(entry['opt_steps'])} | {_fmt_num(entry['wiki_ppl'], 2)} | "
            f"{_fmt_num(entry['wiki_bpb'], 4)} | {_fmt_delta(entry['forgetting_delta_wiki_ppl'], 2)} | "
            f"{_fmt_num(entry['final_sft_val_ppl'], 2)} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_latex_tables(summary: dict[str, Any]) -> str:
    """Sinh các bảng LaTeX chuẩn ACL (booktabs) cho cả 5 nội dung phân tích."""
    blocks: list[str] = ["% Tự động sinh bởi scripts/scaling/analyze_deep_27m_suite.py", ""]

    # Table 1: Baselines + Model Scaling
    blocks.extend(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Mô hình} & \textbf{Phi-Emb} & \textbf{Wiki PPL$\downarrow$} & \textbf{Mixed PPL$\downarrow$} & \textbf{Mixed BPB$\downarrow$} \\",
            r"\midrule",
        ]
    )
    for r in summary["model_scaling"]["runs"]:
        blocks.append(
            f"{r['label']} & {_fmt_int_m(r['n_params_non_embedding'])} & "
            f"{_fmt_num(r['wiki_ppl'], 2)} & {_fmt_num(r['mixed_ppl'], 2)} & {_fmt_num(r['mixed_bpb'], 4)} \\\\"
        )
    blocks.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Đối chiếu Baseline và Model Scaling trên cùng corpus đa nguồn (163,84M token).}",
            r"\label{tab:deep27m_model_scaling}",
            r"\end{table}",
            "",
        ]
    )

    # Table 2: Data Scaling
    blocks.extend(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"\textbf{Tỷ lệ} & \textbf{Tokens} & \textbf{Epochs} & \textbf{Wiki PPL$\downarrow$} & \textbf{Mixed PPL$\downarrow$} & \textbf{Gap} \\",
            r"\midrule",
        ]
    )
    for r in summary["data_scaling"]["runs"]:
        blocks.append(
            f"{r['level'].replace('%', r'\%')} & {_fmt_int_m(r['train_tokens'])} & {_fmt_num(r['epochs'], 2)} & "
            f"{_fmt_num(r['wiki_ppl'], 2)} & {_fmt_num(r['mixed_ppl'], 2)} & {_fmt_delta(r['generalization_gap'], 4)} \\\\"
        )
    blocks.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Kết quả Data Scaling (10\%, 30\%, 100\%) của GPT-Deep-27M ở cùng ngân sách 163,84M token.}",
            r"\label{tab:deep27m_data_scaling}",
            r"\end{table}",
            "",
        ]
    )

    # Table 3: Pretrain Ablation
    blocks.extend(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Biến thể} & \textbf{Wiki PPL$\downarrow$} & \textbf{$\Delta$ Wiki} & \textbf{Mixed PPL$\downarrow$} & \textbf{$\Delta$ Mixed} \\",
            r"\midrule",
        ]
    )
    for r in summary["ablation"]["runs"]:
        blocks.append(
            f"{r['label']} & {_fmt_num(r['wiki_ppl'], 2)} & {_fmt_delta(r['delta_wiki_ppl'], 2)} & "
            f"{_fmt_num(r['mixed_ppl'], 2)} & {_fmt_delta(r['delta_mixed_ppl'], 2)} \\\\"
        )
    blocks.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Kết quả Ablation cho GPT-Deep-27M (RoPE vs Learned, Dropout 0,1 vs 0,0, sâu 12x384 vs rộng 6x512).}",
            r"\label{tab:deep27m_ablation}",
            r"\end{table}",
            "",
        ]
    )

    # Table 4: Token Scaling + SFT Replay
    sft = summary["sft_ablation"]
    ts_runs = summary["token_scaling"]["runs"]
    blocks.extend(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lcccc}",
            r"\toprule",
            r"\textbf{Cấu hình} & \textbf{Tokens / Steps} & \textbf{Wiki PPL$\downarrow$} & \textbf{Wiki BPB$\downarrow$} & \textbf{SFT Val PPL$\downarrow$} \\",
            r"\midrule",
        ]
    )
    for r in ts_runs:
        blocks.append(
            f"{r['label']} & {_fmt_int_m(r['tokens_seen'])} & {_fmt_num(r['wiki_ppl'], 2)} & {_fmt_num(r['wiki_bpb'], 4)} & — \\\\"
        )
    blocks.extend(
        [
            r"\midrule",
            (
                f"SFT + 18\\% Replay & {_fmt_int(sft['replay_18pct']['opt_steps'])} steps & "
                f"{_fmt_num(sft['replay_18pct']['wiki_ppl'], 2)} & {_fmt_num(sft['replay_18pct']['wiki_bpb'], 4)} & "
                f"{_fmt_num(sft['replay_18pct']['final_sft_val_ppl'], 2)} \\\\"
            ),
            (
                f"SFT + 0\\% Replay & {_fmt_int(sft['no_replay_0pct']['opt_steps'])} steps & "
                f"{_fmt_num(sft['no_replay_0pct']['wiki_ppl'], 2)} & {_fmt_num(sft['no_replay_0pct']['wiki_bpb'], 4)} & "
                f"{_fmt_num(sft['no_replay_0pct']['final_sft_val_ppl'], 2)} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Ảnh hưởng của ngân sách token (5k vs 30k bước) và tỷ lệ Pretrain Replay (0\% vs 18\%) trong SFT.}",
            r"\label{tab:deep27m_token_sft}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(blocks)


def _save_fig(fig: plt.Figure, figs_dir: Path, stem: str) -> None:
    figs_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(figs_dir / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_scaling(summary: dict[str, Any], figs_dir: Path) -> None:
    rows = summary["model_scaling"]["runs"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    gpt_wiki = [
        (r["n_params_non_embedding"], r["wiki_nll"], r["label"])
        for r in rows
        if r.get("is_gpt") and r.get("n_params_non_embedding") and r.get("wiki_nll") is not None
    ]
    gpt_mixed = [
        (r["n_params_non_embedding"], r["mixed_nll"], r["label"])
        for r in rows
        if r.get("is_gpt") and r.get("n_params_non_embedding") and r.get("mixed_nll") is not None
    ]
    baselines = [r for r in rows if not r.get("is_gpt") and (r.get("wiki_nll") is not None or r.get("mixed_nll") is not None)]

    if not gpt_wiki and not gpt_mixed and not baselines:
        ax.text(0.5, 0.5, "Chưa có dữ liệu Model Scaling", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        _save_fig(fig, figs_dir, "deep_27m_model_scaling")
        return

    for pts, fit_info, color, marker, series_label in (
        (gpt_wiki, summary["model_scaling"].get("fits_wiki"), "#1f77b4", "o", "GPT Test Wiki NLL"),
        (gpt_mixed, summary["model_scaling"].get("fits_mixed"), "#d62728", "s", "GPT Test Mixed NLL"),
    ):
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        ax.scatter(xs, ys, color=color, marker=marker, s=55, zorder=4, label=series_label)
        for x_val, y_val, lbl in pts:
            short = lbl.replace("GPT-", "").split()[0]
            ax.annotate(short, (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        if fit_info and "power_law" in fit_info and len(xs) >= 2:
            pl = fit_info["power_law"]
            x_grid = np.geomspace(xs.min() * 0.9, xs.max() * 1.1, 100)
            y_grid = pl["a"] * np.power(x_grid, pl["b"])
            ax.plot(
                x_grid,
                y_grid,
                linestyle="--",
                color=color,
                alpha=0.8,
                label=f"Fit b={pl['b']:.4f} (R²={pl['r2']:.3f})",
            )

    for b, style, col in zip(baselines, (":", "-."), ("#7f7f7f", "#9467bd")):
        y_ref = b.get("mixed_nll") if b.get("mixed_nll") is not None else b.get("wiki_nll")
        if y_ref is not None:
            ax.axhline(y_ref, linestyle=style, color=col, linewidth=1.4, label=f"{b['label']} ({y_ref:.3f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tham số phi-embedding $N$ (các mô hình GPT)")
    ax.set_ylabel("Test NLL (nats/token)")
    ax.set_title("Baseline & Model Scaling trên Corpus Đa nguồn (5k steps)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5)
    _save_fig(fig, figs_dir, "deep_27m_model_scaling")


def plot_data_scaling(summary: dict[str, Any], figs_dir: Path) -> None:
    rows = summary["data_scaling"]["runs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    wiki_pts = [(r["fraction"] * 100, r["wiki_nll"]) for r in rows if r.get("wiki_nll") is not None]
    mixed_pts = [(r["fraction"] * 100, r["mixed_nll"]) for r in rows if r.get("mixed_nll") is not None]
    if wiki_pts:
        ax1.plot([p[0] for p in wiki_pts], [p[1] for p in wiki_pts], "-o", color="#1f77b4", label="Test Wiki NLL")
    if mixed_pts:
        ax1.plot([p[0] for p in mixed_pts], [p[1] for p in mixed_pts], "-s", color="#d62728", label="Test Mixed NLL")
    if not wiki_pts and not mixed_pts:
        ax1.text(0.5, 0.5, "Chưa có dữ liệu Test NLL", ha="center", va="center", transform=ax1.transAxes)
    else:
        ax1.set_xticks([10, 30, 100])
        ax1.legend(fontsize=8)
    ax1.set_xlabel("Tỷ lệ dữ liệu train (%)")
    ax1.set_ylabel("Test NLL (nats/token)")
    ax1.set_title("Data Scaling (163,84M tokens)")
    ax1.grid(True, alpha=0.25)

    val_pts = [(r["fraction"] * 100, r["final_val_loss"]) for r in rows if r.get("final_val_loss") is not None]
    trn_pts = [(r["fraction"] * 100, r["tail_train_loss"]) for r in rows if r.get("tail_train_loss") is not None]
    if val_pts:
        ax2.plot([p[0] for p in val_pts], [p[1] for p in val_pts], "-o", color="#2ca02c", label="Final Val Loss")
    if trn_pts:
        ax2.plot([p[0] for p in trn_pts], [p[1] for p in trn_pts], "--^", color="#ff7f0e", label="Tail Train Loss")
    if not val_pts and not trn_pts:
        ax2.text(0.5, 0.5, "Chưa có log huấn luyện", ha="center", va="center", transform=ax2.transAxes)
    else:
        ax2.set_xticks([10, 30, 100])
        ax2.legend(fontsize=8)
    ax2.set_xlabel("Tỷ lệ dữ liệu train (%)")
    ax2.set_ylabel("Loss (nats/token)")
    ax2.set_title("Generalization Gap (Val vs Train)")
    ax2.grid(True, alpha=0.25)

    _save_fig(fig, figs_dir, "deep_27m_data_scaling")


def plot_ablation(summary: dict[str, Any], figs_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    abl_rows = [
        r for r in summary["ablation"]["runs"] if r.get("wiki_ppl") is not None or r.get("mixed_ppl") is not None
    ]
    if abl_rows:
        labels = [r["label"] for r in abl_rows]
        x = np.arange(len(labels))
        width = 0.36
        wiki_vals = [r["wiki_ppl"] or 0.0 for r in abl_rows]
        mixed_vals = [r["mixed_ppl"] or 0.0 for r in abl_rows]
        ax1.bar(x - width / 2, wiki_vals, width, label="Test Wiki PPL", color="#1f77b4")
        ax1.bar(x + width / 2, mixed_vals, width, label="Test Mixed PPL", color="#d62728")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8)
        ax1.legend(fontsize=8)
    else:
        ax1.text(0.5, 0.5, "Chưa có dữ liệu Pretrain Ablation", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_ylabel("Perplexity (thấp hơn là tốt hơn)")
    ax1.set_title("Pretrain Ablation (5k steps)")
    ax1.grid(True, axis="y", alpha=0.25)

    sft = summary["sft_ablation"]
    sft_items = [
        ("Pretrain 30k", sft.get("pretrain_wiki_ppl_ref"), "#2ca02c"),
        ("SFT 18% Replay", sft["replay_18pct"].get("wiki_ppl"), "#1f77b4"),
        ("SFT 0% Replay", sft["no_replay_0pct"].get("wiki_ppl"), "#d62728"),
    ]
    valid_sft = [(lbl, val, col) for lbl, val, col in sft_items if val is not None]
    if valid_sft:
        bars = ax2.bar(
            [it[0] for it in valid_sft],
            [it[1] for it in valid_sft],
            color=[it[2] for it in valid_sft],
            width=0.5,
        )
        ax2.margins(y=0.15)
        for bar, (_, val, _) in zip(bars, valid_sft):
            ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "Chưa có dữ liệu SFT Ablation", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_ylabel("Test Wiki PPL")
    ax2.set_title("SFT Catastrophic Forgetting (0% vs 18% Replay)")
    ax2.grid(True, axis="y", alpha=0.25)

    _save_fig(fig, figs_dir, "deep_27m_ablation")


def run_analysis(
    runs_dir: Path,
    results_dir: Path,
    figs_dir: Path,
    data_dir: Path,
    baseline_run_dir: Path,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = collect_suite_summary(runs_dir, results_dir, data_dir, baseline_run_dir)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (results_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    (results_dir / "tables.tex").write_text(render_latex_tables(summary), encoding="utf-8")

    plot_model_scaling(summary, figs_dir)
    plot_data_scaling(summary, figs_dir)
    plot_ablation(summary, figs_dir)
    print(f"[+] Wrote analysis outputs to {results_dir} and figures to {figs_dir}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tổng hợp kết quả bộ thí nghiệm thống nhất GPT-Deep-27M")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/deep_27m_suite"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/deep_27m_suite"))
    ap.add_argument("--figs-dir", type=Path, default=Path("figs"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed_multidomain"))
    ap.add_argument("--baseline-run-dir", type=Path, default=Path("runs/gpt_deep_27m"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    run_analysis(
        runs_dir=args.runs_dir,
        results_dir=args.results_dir,
        figs_dir=args.figs_dir,
        data_dir=args.data_dir,
        baseline_run_dir=args.baseline_run_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
