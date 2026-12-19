"""Vector figures for the fixed-budget experiments and GPT-Deep learning curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

BLUE, ORANGE, GREEN = "#164978", "#AD4718", "#007464"


def axis(width=3.25, height=1.85):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.45, color="#d6dce1")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
    return fig, ax


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    if name in {"model_scaling", "data_scaling"}:
        fig.savefig(out / f"{name}.png", dpi=220)
    plt.close(fig)


def training_curves(out, name, log, window):
    fig, ax = axis(height=1.95)
    valid = [row for row in log if "val_loss" in row]
    x = [row["tokens_seen"] / 1e6 for row in log]
    y = np.convolve([r["train_loss"] for r in log], np.ones(window) / window, mode="valid")
    ax.plot(x[window - 1:], y, lw=1.3, color=BLUE, label="Huấn luyện")
    ax.plot([row["tokens_seen"] / 1e6 for row in valid], [row["val_loss"] for row in valid],
            marker="o", ms=2.8, lw=1.1, color=ORANGE, label="Xác thực")
    ax.set(xlim=(0, x[-1]), xlabel="Triệu lượt token", ylabel="NLL (nat/token)")
    ax.legend()
    save(fig, out, name)


def scaling_figures(out, fit, scaling, data):
    fig, ax = axis(height=2.08)
    x = np.array([r["n_params_non_embedding"] for r in scaling])
    y = [r["mean_nll_nats_mean"] for r in scaling]
    ax.loglog(x / 1e6, fit["a"] * x ** (-fit["b"]), color=BLUE, lw=1.3, label="Hàm lũy thừa")
    for i, r in enumerate(scaling):
        ax.errorbar(x[i] / 1e6, y[i], yerr=r["mean_nll_nats_std"], color=ORANGE, marker="o",
                    ms=4, capsize=3, lw=1.3)
        ax.annotate(r["size"].upper(), (x[i] / 1e6, y[i]), xytext=(3, 5), textcoords="offset points")
    ax.set(xlim=(.29, 29), ylim=(4.05, 5.31), xlabel="Triệu tham số ngoài embedding", ylabel="NLL kiểm thử")
    ax.set_xticks([.4, 1, 2, 5, 10, 20], ["0,4", "1", "2", "5", "10", "20"])
    ax.set_yticks([4.2, 4.4, 4.6, 4.8, 5], ["4,2", "4,4", "4,6", "4,8", "5,0"])
    for dim in (ax.xaxis, ax.yaxis):
        dim.set_minor_formatter(NullFormatter())
    ax.legend(loc="upper right")
    save(fig, out, "model_scaling")

    fig, ax = axis(height=2.05)
    x = np.arange(len(data))
    for key, color, marker, label in (("tail_train_loss", BLUE, "o", "Train"),
                                      ("val_loss", ORANGE, "s", "Val"),
                                      ("mean_nll_nats", GREEN, "^", "Test")):
        ax.plot(x, [r[key] for r in data], color=color, marker=marker, ms=4, lw=1.1, label=label)
    ax.set_xticks(x, [f"{r['corpus_percent']}%" for r in data])
    ax.set(xlabel="Tỷ lệ corpus huấn luyện", ylabel="NLL (nat/token)", ylim=(4.02, 4.38))
    ax.legend(ncols=3, loc="upper center")
    save(fig, out, "data_scaling")


def paired_bars(out, file, labels, ylabel, series, height=1.98):
    fig, ax = axis(height=height)
    x = np.arange(len(labels))
    width = .34
    for i, (name, values) in enumerate(series):
        ax.bar(x + (i - .5) * width, values, width, color=(BLUE, ORANGE)[i], label=name)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.19)
    ax.legend(loc="upper center", ncols=2)
    save(fig, out, file)


def plot_report(root, out, study, deep, scaling, fit):
    import json

    plt.rcParams.update({"font.size": 8.3, "axes.spines.top": False, "axes.spines.right": False})
    summary = json.loads((root / study / "results/summary.json").read_text(encoding="utf-8"))
    short = summary["5000"]["rows"]
    size_rows = [point | {"mean_nll_nats_mean": point["mean_nll"],
                          "mean_nll_nats_std": point["std_nll"]} for point in scaling]
    data_rows = [short[run] | {"corpus_percent": percent} for percent, run in (
        (10, "gpt_xl_data_10"), (30, "gpt_xl_data_30"), (100, "gpt_xl_s42"),
    )]
    scaling_figures(out, fit["power_law"], size_rows, data_rows)
    labels = ("Vị trí học", "RoPE", "RoPE dropout 0")
    keys = ("gpt_xl_position_alt", "gpt_xl_s42", "gpt_xl_dropout_0")
    paired_bars(out, "ablation", labels, "PPL", [
        ("Validation", [short[key]["val_ppl"] for key in keys]),
        ("Test", [short[key]["perplexity"] for key in keys]),
    ])
    for name, source, stop in (
        ("xl_loss", study / "gpt_xl_s42/train/metrics.jsonl", 5000),
        ("deep_loss", deep / "metrics_pretrain.jsonl", 30000),
    ):
        rows = [json.loads(line) for line in (root / source).read_text(encoding="utf-8").splitlines() if line]
        log = [row for row in rows if row["step"] <= stop and "train_loss" in row]
        training_curves(out, name, log, window=15)
