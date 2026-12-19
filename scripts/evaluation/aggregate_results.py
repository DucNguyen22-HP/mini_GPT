"""Aggregate evaluation JSON files into Table 1 (Markdown, CSV, and LaTeX)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

COLUMNS = [
    "Mô hình",
    "Tham số tổng (triệu)",
    "Tham số không tính embedding (triệu)",
    "PPL test",
    "BPB test",
]

DASH = "–"

MODEL_SPECS = [
    ("ngram", "n-gram"),
    ("lstm", "LSTM"),
    ("gpt_l", "GPT-L"),
    ("gpt_xl", "GPT-XL"),
]


@dataclass
class ModelRow:
    label: str
    source_file: str
    n_params: int | None
    n_params_non_embedding: int | None
    perplexity: float
    bits_per_byte: float
    target_tokens: int | None
    utf8_bytes: int | None
    inconsistent: bool = False


def _find_model_file(results_dir: Path, key: str) -> Path | None:
    if key == "ngram":
        exact = results_dir / "ngram.json"
        if exact.is_file():
            return exact
        matches = sorted(p for p in results_dir.glob("ngram*.json") if p.is_file())
        return matches[0] if matches else None

    candidate = results_dir / f"{key}.json"
    return candidate if candidate.is_file() else None


def load_rows(results_dir: Path) -> list[ModelRow]:
    """Load available model result JSONs in fixed order: n-gram, LSTM, GPT-L, GPT-XL."""
    rows: list[ModelRow] = []
    for key, label in MODEL_SPECS:
        path = _find_model_file(results_dir, key)
        if path is None:
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        rows.append(
            ModelRow(
                label=label,
                source_file=path.name,
                n_params=data.get("n_params"),
                n_params_non_embedding=data.get("n_params_non_embedding"),
                perplexity=float(data["perplexity"]),
                bits_per_byte=float(data["bits_per_byte"]),
                target_tokens=data.get("target_tokens"),
                utf8_bytes=data.get("utf8_bytes"),
            )
        )
    return rows


def check_consistency(rows: Sequence[ModelRow]) -> list[str]:
    """Verify every row shares the same target_tokens and utf8_bytes.

    Marks inconsistent rows with `inconsistent = True` and returns warning messages.
    """
    if len(rows) <= 1:
        return []

    warnings: list[str] = []
    for field in ("target_tokens", "utf8_bytes"):
        values = [getattr(r, field) for r in rows]
        if len(set(values)) <= 1:
            continue
        ref_value = Counter(values).most_common(1)[0][0]
        for row in rows:
            val = getattr(row, field)
            if val != ref_value:
                row.inconsistent = True
                warnings.append(
                    f"CẢNH BÁO: Dòng '{row.label}' ({row.source_file}) có "
                    f"{field}={val} khác với giá trị chuẩn {field}={ref_value}."
                )
    return warnings


def _fmt_millions(n_params: int | None) -> str:
    if n_params is None:
        return DASH
    return f"{n_params / 1e6:.2f}"


def format_row(row: ModelRow) -> list[str]:
    model_name = f"{row.label}*" if row.inconsistent else row.label
    return [
        model_name,
        _fmt_millions(row.n_params),
        _fmt_millions(row.n_params_non_embedding),
        f"{row.perplexity:.1f}",
        f"{row.bits_per_byte:.3f}",
    ]


def render_markdown(rows: Sequence[ModelRow]) -> str:
    header = "| " + " | ".join(COLUMNS) + " |"
    sep = "| --- | ---: | ---: | ---: | ---: |"
    body = ["| " + " | ".join(format_row(r)) + " |" for r in rows]
    return "\n".join([header, sep, *body]) + "\n"


def render_latex(rows: Sequence[ModelRow]) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        " & ".join(COLUMNS) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(format_row(r)) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def write_csv(rows: Sequence[ModelRow], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow(format_row(r))


def aggregate_results(
    results_dir: Path,
    out_md: Path,
    out_csv: Path,
    out_tex: Path,
) -> tuple[list[ModelRow], list[str]]:
    rows = load_rows(results_dir)
    warnings = check_consistency(rows)
    for msg in warnings:
        print(msg, file=sys.stderr)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(rows), encoding="utf-8")

    write_csv(rows, out_csv)

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(render_latex(rows), encoding="utf-8")

    return rows, warnings


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gom kết quả đánh giá thành Bảng 1 (Markdown, CSV, LaTeX)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Thư mục chứa các file JSON kết quả.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("results/table1.md"),
        help="Đường dẫn file Markdown đầu ra.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/table1.csv"),
        help="Đường dẫn file CSV đầu ra.",
    )
    parser.add_argument(
        "--out-tex",
        type=Path,
        default=Path("results/table1.tex"),
        help="Đường dẫn file LaTeX đầu ra.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    aggregate_results(
        results_dir=args.results_dir,
        out_md=args.out_md,
        out_csv=args.out_csv,
        out_tex=args.out_tex,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
