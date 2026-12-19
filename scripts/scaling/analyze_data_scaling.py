import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


FULL_TRAIN_TOKENS = 23_514_725
TOKEN_BUDGET = 2500 * 8192
TAIL_MIN_STEP = 2300

DEFAULT_RESULTS_DIR = Path("results/data_scaling")
DEFAULT_FULL_RESULT = Path("results/gpt_l.json")
DEFAULT_METRICS_10 = Path("runs/data_scaling/gpt_l_10/metrics.jsonl")
DEFAULT_METRICS_30 = Path("runs/data_scaling/gpt_l_30/metrics.jsonl")
DEFAULT_METRICS_FULL = Path("runs/gpt_l/metrics.jsonl")
DEFAULT_OUT_CSV = Path("results/data_scaling_points.csv")
DEFAULT_OUT_JSON = Path("results/data_scaling_summary.json")
DEFAULT_FIGS_DIR = Path("figs")

CSV_FIELDNAMES = [
    "level",
    "train_tokens",
    "data_fraction",
    "epochs",
    "mean_nll_nats",
    "perplexity",
    "bits_per_byte",
    "final_val_loss",
    "tail_train_loss_mean",
    "generalization_gap",
]

CAVEATS = [
    "Chỉ có 3 mức dữ liệu (10%, 30%, 100%), không khớp luật lũy thừa mà chỉ báo cáo độ dốc cục bộ.",
    "Mỗi mức dữ liệu chỉ huấn luyện với 1 seed (seed=42), chưa ước lượng được phương sai giữa các seed.",
    "Ngân sách huấn luyện cố định (2,500 bước × 8,192 = 20.48M token thấy), nên mức dữ liệu nhỏ hơn lặp nhiều epoch hơn.",
    "Các lần chạy có thể thực hiện trên phần cứng khác nhau giữa huấn luyện và đánh giá, có thể tạo sai khác số học nhỏ.",
    "Giá trị train_loss trong log huấn luyện bao gồm dropout (0.1), còn val_loss đo ở chế độ eval (không dropout).",
    "val.bin khó hơn dữ liệu train khoảng 0.1 nat (mức 100% chỉ thấy 0.87 epoch mà gap vẫn dương), nên gap val-train gồm một độ lệch cơ sở và không hoàn toàn là overfit",
]


def load_metrics_jsonl(path: str | Path) -> list[dict]:
    """Read a metrics.jsonl file into a list of parsed dicts."""
    metrics_path = Path(path)
    rows: list[dict] = []
    with metrics_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def summarize_metrics(
    metrics_path: str | Path | None,
    tail_min_step: int = TAIL_MIN_STEP,
) -> dict[str, float | None]:
    """
    Extract final val_loss (at last logged validation step, e.g. 2500),
    mean train_loss for rows with step >= tail_min_step, and gap = val - train.
    Returns all None values when metrics_path is None or does not exist.
    """
    if metrics_path is None:
        return {
            "final_val_loss": None,
            "tail_train_loss_mean": None,
            "generalization_gap": None,
        }
    path = Path(metrics_path)
    if not path.exists():
        return {
            "final_val_loss": None,
            "tail_train_loss_mean": None,
            "generalization_gap": None,
        }

    rows = load_metrics_jsonl(path)
    val_rows = [r for r in rows if "val_loss" in r and r["val_loss"] is not None]
    tail_train_losses = [
        float(r["train_loss"])
        for r in rows
        if int(r["step"]) >= tail_min_step and "train_loss" in r and r["train_loss"] is not None
    ]

    final_val_loss: float | None = None
    if val_rows:
        last_val_row = max(val_rows, key=lambda r: int(r["step"]))
        final_val_loss = float(last_val_row["val_loss"])

    tail_train_mean: float | None = None
    if tail_train_losses:
        tail_train_mean = sum(tail_train_losses) / len(tail_train_losses)

    gap: float | None = None
    if final_val_loss is not None and tail_train_mean is not None:
        gap = final_val_loss - tail_train_mean

    return {
        "final_val_loss": final_val_loss,
        "tail_train_loss_mean": tail_train_mean,
        "generalization_gap": gap,
    }


def compute_local_slope(nll_i: float, tokens_i: int, nll_j: float, tokens_j: int) -> float:
    """Compute local slope (NLL_j - NLL_i) / ln(D_j / D_i)."""
    if tokens_i <= 0 or tokens_j <= 0:
        raise ValueError("Token counts must be positive")
    if tokens_i == tokens_j:
        raise ValueError("Token counts must differ to compute local slope")
    return (float(nll_j) - float(nll_i)) / math.log(float(tokens_j) / float(tokens_i))


def _load_eval_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def analyze_data_scaling(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    full_result_path: str | Path = DEFAULT_FULL_RESULT,
    metrics_10: str | Path | None = DEFAULT_METRICS_10,
    metrics_30: str | Path | None = DEFAULT_METRICS_30,
    metrics_full: str | Path | None = DEFAULT_METRICS_FULL,
    full_train_tokens: int = FULL_TRAIN_TOKENS,
    token_budget: int = TOKEN_BUDGET,
    tail_min_step: int = TAIL_MIN_STEP,
) -> dict:
    """Aggregate 10%, 30%, 100% GPT-L data scaling evaluation and training metrics."""
    res_dir = Path(results_dir)
    eval_10 = _load_eval_json(res_dir / "gpt_l_10.json")
    eval_30 = _load_eval_json(res_dir / "gpt_l_30.json")
    eval_100 = _load_eval_json(full_result_path)

    tokens_10 = int(eval_10["train_tokens"])
    tokens_30 = int(eval_30["train_tokens"])
    tokens_100 = int(eval_100.get("train_tokens", full_train_tokens))

    specs = [
        ("10%", tokens_10, eval_10, metrics_10),
        ("30%", tokens_30, eval_30, metrics_30),
        ("100%", tokens_100, eval_100, metrics_full),
    ]

    points: list[dict] = []
    metrics_sources: dict[str, str | None] = {}
    for level, n_tokens, eval_data, m_path in specs:
        m_summary = summarize_metrics(m_path, tail_min_step=tail_min_step)
        resolved_m_path = (
            Path(m_path).as_posix()
            if m_path is not None and Path(m_path).exists()
            else None
        )
        metrics_sources[level] = resolved_m_path
        points.append(
            {
                "level": level,
                "train_tokens": n_tokens,
                "data_fraction": n_tokens / float(tokens_100),
                "epochs": float(token_budget) / float(n_tokens),
                "mean_nll_nats": float(eval_data["mean_nll_nats"]),
                "perplexity": float(eval_data["perplexity"]),
                "bits_per_byte": float(eval_data["bits_per_byte"]),
                "final_val_loss": m_summary["final_val_loss"],
                "tail_train_loss_mean": m_summary["tail_train_loss_mean"],
                "generalization_gap": m_summary["generalization_gap"],
            }
        )

    full_gap = points[-1]["generalization_gap"]
    for point in points:
        if point["generalization_gap"] is not None and full_gap is not None:
            point["gap_excess_vs_full"] = point["generalization_gap"] - full_gap
        else:
            point["gap_excess_vs_full"] = None

    local_slopes: list[dict] = []
    for p_i, p_j in zip(points[:-1], points[1:]):
        slope = compute_local_slope(
            p_i["mean_nll_nats"],
            p_i["train_tokens"],
            p_j["mean_nll_nats"],
            p_j["train_tokens"],
        )
        local_slopes.append(
            {
                "from_level": p_i["level"],
                "to_level": p_j["level"],
                "from_tokens": p_i["train_tokens"],
                "to_tokens": p_j["train_tokens"],
                "delta_nll": p_j["mean_nll_nats"] - p_i["mean_nll_nats"],
                "ln_token_ratio": math.log(p_j["train_tokens"] / float(p_i["train_tokens"])),
                "slope_nll_per_ln_tokens": slope,
            }
        )

    nll_10, nll_30, nll_100 = (p["mean_nll_nats"] for p in points)
    order_violated = not (nll_10 > nll_30 > nll_100)

    return {
        "token_budget": int(token_budget),
        "full_train_tokens": int(tokens_100),
        "tail_min_step": int(tail_min_step),
        "order_violated": bool(order_violated),
        "points": points,
        "local_slopes": local_slopes,
        "metrics_sources": metrics_sources,
        "caveats": list(CAVEATS),
    }


def write_outputs(summary: dict, out_csv: str | Path, out_json: str | Path) -> None:
    """Write points CSV and full summary JSON."""
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for point in summary["points"]:
            row = {
                key: ("" if point[key] is None else point[key])
                for key in CSV_FIELDNAMES
            }
            writer.writerow(row)

    json_path = Path(out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def moving_average(values: Sequence[float], window: int = 10) -> list[float]:
    """Causal trailing moving average over up to `window` consecutive points."""
    if window <= 0:
        raise ValueError("window must be positive")
    out: list[float] = []
    running_sum = 0.0
    for idx, val in enumerate(values):
        running_sum += float(val)
        if idx >= window:
            running_sum -= float(values[idx - window])
        count = min(idx + 1, window)
        out.append(running_sum / count)
    return out


def _format_tokens_label(n_tokens: int) -> str:
    if n_tokens >= 1_000_000:
        return f"{n_tokens / 1_000_000:.1f}M"
    if n_tokens >= 1_000:
        return f"{n_tokens / 1_000:.1f}k"
    return str(n_tokens)


def _format_epoch_label(epochs: float) -> str:
    if epochs >= 1.0:
        return f"{epochs:.1f} epoch"
    return f"{epochs:.2f} epoch"


def plot_data_scaling(
    summary: dict,
    figs_dir: str | Path = DEFAULT_FIGS_DIR,
) -> tuple[Path, Path]:
    """Plot test NLL vs unique training tokens (log x-axis with plain labels, linear y-axis)."""
    out_dir = Path(figs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "data_scaling.png"
    pdf_path = out_dir / "data_scaling.pdf"

    points = summary["points"]
    tokens = [int(p["train_tokens"]) for p in points]
    nlls = [float(p["mean_nll_nats"]) for p in points]
    epochs = [float(p["epochs"]) for p in points]
    levels = [str(p["level"]) for p in points]

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    ax.plot(
        tokens,
        nlls,
        "-o",
        color="#1f77b4",
        linewidth=2.0,
        markersize=7,
        label="GPT-L (ngân sách cố định 20.48M token, 1 seed)",
        zorder=4,
    )

    for idx, (tok, nll, ep, lvl) in enumerate(zip(tokens, nlls, epochs, levels)):
        if idx < len(tokens) - 1:
            xytext, ha = (8, 8), "left"
        else:
            xytext, ha = (-6, 22), "right"
        ax.annotate(
            f"{lvl} ({_format_epoch_label(ep)})",
            (tok, nll),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            fontsize=8.5,
        )

    ax.set_xscale("log")
    ax.set_xticks(tokens)
    ax.set_xticklabels([_format_tokens_label(t) for t in tokens])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    y_min, y_max = min(nlls), max(nlls)
    y_pad = max((y_max - y_min) * 0.25, 0.02)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    ax.set_xlim(min(tokens) * 0.78, max(tokens) * 1.28)
    ax.set_xlabel("Số token huấn luyện duy nhất (D)")
    ax.set_ylabel("Test NLL trung bình (nats/token)")
    ax.set_title(
        "Data scaling của GPT-L theo số token duy nhất\n"
        "(ngân sách cố định 20.48M token, 1 seed)"
    )
    ax.grid(True, which="major", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def plot_data_gap(
    metrics_paths: dict[str, str | Path | None],
    figs_dir: str | Path = DEFAULT_FIGS_DIR,
    smooth_window: int = 10,
) -> tuple[Path, Path]:
    """Plot val_loss (solid) and smoothed train_loss (dashed, same color) over training steps."""
    out_dir = Path(figs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "data_gap.png"
    pdf_path = out_dir / "data_gap.pdf"

    palette = {
        "10%": "#d62728",
        "30%": "#ff7f0e",
        "100%": "#1f77b4",
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
    has_data = False

    for level in ("10%", "30%", "100%"):
        m_path = metrics_paths.get(level)
        if m_path is None:
            continue
        path = Path(m_path)
        if not path.exists():
            continue

        rows = load_metrics_jsonl(path)
        val_steps = [int(r["step"]) for r in rows if "val_loss" in r and r["val_loss"] is not None]
        val_losses = [float(r["val_loss"]) for r in rows if "val_loss" in r and r["val_loss"] is not None]
        tr_steps = [int(r["step"]) for r in rows if "train_loss" in r and r["train_loss"] is not None]
        tr_losses = [float(r["train_loss"]) for r in rows if "train_loss" in r and r["train_loss"] is not None]

        color = palette.get(level, "#2ca02c")
        if val_steps:
            has_data = True
            ax.plot(
                val_steps,
                val_losses,
                "-o",
                color=color,
                linewidth=2.0,
                markersize=3.5,
                label=f"{level} - val loss",
                zorder=4,
            )
        if tr_steps:
            has_data = True
            tr_smooth = moving_average(tr_losses, window=smooth_window)
            ax.plot(
                tr_steps,
                tr_smooth,
                "--",
                color=color,
                linewidth=1.5,
                alpha=0.85,
                label=f"{level} - train loss (trượt {smooth_window} log)",
                zorder=3,
            )

    if not has_data:
        ax.text(
            0.5,
            0.5,
            "Không tìm thấy dữ liệu metrics.jsonl",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlim(400, 2500)
    ax.set_ylim(4.2, 6.5)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useOffset=False))
    ax.set_xlabel("Bước huấn luyện (step)")
    ax.set_ylabel("Loss (nats/token)")
    ax.set_title("Đường cong val loss (nét liền) và train loss làm mượt (nét đứt) - GPT-L")
    ax.grid(True, linestyle=":", alpha=0.45)
    if has_data:
        ax.legend(fontsize=8.0, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def format_summary_table(summary: dict) -> str:
    """Format a human-readable summary table for terminal output."""
    header = (
        f"{'Level':<6} | {'Train Tokens':>12} | {'Frac':>6} | {'Epochs':>6} | "
        f"{'Test NLL':>8} | {'PPL':>8} | {'BPB':>6} | {'Val2500':>8} | {'Train>=2300':>11} | {'Gap':>7}"
    )
    lines = [header, "-" * len(header)]
    for p in summary["points"]:
        val_s = f"{p['final_val_loss']:.4f}" if p["final_val_loss"] is not None else "N/A"
        tr_s = f"{p['tail_train_loss_mean']:.4f}" if p["tail_train_loss_mean"] is not None else "N/A"
        gap_s = f"{p['generalization_gap']:.4f}" if p["generalization_gap"] is not None else "N/A"
        lines.append(
            f"{p['level']:<6} | {p['train_tokens']:>12,} | {p['data_fraction']:>6.3f} | "
            f"{p['epochs']:>6.2f} | {p['mean_nll_nats']:>8.4f} | {p['perplexity']:>8.2f} | "
            f"{p['bits_per_byte']:>6.4f} | {val_s:>8} | {tr_s:>11} | {gap_s:>7}"
        )
    lines.append("")
    lines.append("Độ dốc cục bộ (ΔNLL / Δln(D)):")
    for s in summary["local_slopes"]:
        lines.append(
            f"  {s['from_level']} -> {s['to_level']}: "
            f"ΔNLL={s['delta_nll']:+.4f}, ln(D2/D1)={s['ln_token_ratio']:.4f}, "
            f"slope={s['slope_nll_per_ln_tokens']:+.5f}"
        )
    lines.append(f"order_violated: {summary['order_violated']}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phân tích kết quả data scaling (10%, 30%, 100%) cho GPT-L."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Thư mục chứa gpt_l_10.json và gpt_l_30.json",
    )
    parser.add_argument(
        "--full",
        type=Path,
        default=DEFAULT_FULL_RESULT,
        help="Đường dẫn JSON kết quả mức 100%% (mặc định: results/gpt_l.json)",
    )
    parser.add_argument(
        "--metrics-10",
        type=Path,
        default=DEFAULT_METRICS_10,
        help="Đường dẫn metrics.jsonl mức 10%%",
    )
    parser.add_argument(
        "--metrics-30",
        type=Path,
        default=DEFAULT_METRICS_30,
        help="Đường dẫn metrics.jsonl mức 30%%",
    )
    parser.add_argument(
        "--metrics-full",
        type=Path,
        default=DEFAULT_METRICS_FULL,
        help="Đường dẫn metrics.jsonl mức 100%% (tùy chọn; bỏ qua nếu không tồn tại)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help="Đường dẫn CSV đầu ra",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help="Đường dẫn JSON tóm tắt đầu ra",
    )
    parser.add_argument(
        "--figs-dir",
        type=Path,
        default=DEFAULT_FIGS_DIR,
        help="Thư mục lưu hình data_scaling và data_gap (PNG/PDF)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = analyze_data_scaling(
        results_dir=args.results_dir,
        full_result_path=args.full,
        metrics_10=args.metrics_10,
        metrics_30=args.metrics_30,
        metrics_full=args.metrics_full,
    )
    write_outputs(summary, out_csv=args.out_csv, out_json=args.out_json)
    plot_data_scaling(summary, figs_dir=args.figs_dir)
    plot_data_gap(
        {
            "10%": args.metrics_10,
            "30%": args.metrics_30,
            "100%": args.metrics_full,
        },
        figs_dir=args.figs_dir,
    )
    print(format_summary_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
