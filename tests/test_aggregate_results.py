"""Unit tests for aggregate_results.py using temporary synthetic JSON files."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluation import aggregate_results as ar


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_fake_results(
    tmp_path: Path,
    *,
    include_ngram: bool = True,
    ngram_filename: str = "ngram.json",
    gpt_xl_target_tokens: int = 100000,
    gpt_xl_utf8_bytes: int = 500000,
) -> Path:
    res_dir = tmp_path / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if include_ngram:
        _write_json(
            res_dir / ngram_filename,
            {
                "name": "ngram",
                "order": 3,
                "k": 0.001,
                "context_reset_per_block": 256,
                "target_tokens": 100000,
                "utf8_bytes": 500000,
                "total_nll_nats": 580000.0,
                "mean_nll_nats": 5.8,
                "perplexity": 330.299559,
                "bits_per_byte": 1.743516,
            },
        )

    _write_json(
        res_dir / "lstm.json",
        {
            "name": "lstm",
            "n_params": 17049600,
            "n_params_non_embedding": 6563840,
            "target_tokens": 100000,
            "utf8_bytes": 500000,
            "perplexity": 217.7758,
            "bits_per_byte": 1.605788,
        },
    )

    _write_json(
        res_dir / "gpt_l.json",
        {
            "name": "gpt_l",
            "n_params": 17037312,
            "n_params_non_embedding": 10647552,
            "target_tokens": 100000,
            "utf8_bytes": 500000,
            "perplexity": 112.3823,
            "bits_per_byte": 1.408457,
        },
    )

    _write_json(
        res_dir / "gpt_xl.json",
        {
            "name": "gpt_xl",
            "n_params": 27435008,
            "n_params_non_embedding": 18915328,
            "target_tokens": gpt_xl_target_tokens,
            "utf8_bytes": gpt_xl_utf8_bytes,
            "perplexity": 98.6813,
            "bits_per_byte": 1.369677,
        },
    )
    return res_dir


def test_all_four_models_and_formats(tmp_path: Path, capsys) -> None:
    res_dir = _make_fake_results(tmp_path)
    out_md = tmp_path / "out" / "table1.md"
    out_csv = tmp_path / "out" / "table1.csv"
    out_tex = tmp_path / "out" / "table1.tex"

    rc = ar.main(
        [
            "--results-dir",
            str(res_dir),
            "--out-md",
            str(out_md),
            "--out-csv",
            str(out_csv),
            "--out-tex",
            str(out_tex),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""

    # Markdown: 4 data rows in fixed order, en-dash for n-gram params, PPL 1dp, BPB 3dp
    md_lines = out_md.read_text(encoding="utf-8").strip().splitlines()
    assert len(md_lines) == 6  # header + separator + 4 models
    assert md_lines[2] == "| n-gram | – | – | 330.3 | 1.744 |"
    assert md_lines[3] == "| LSTM | 17.05 | 6.56 | 217.8 | 1.606 |"
    assert md_lines[4] == "| GPT-L | 17.04 | 10.65 | 112.4 | 1.408 |"
    assert md_lines[5] == "| GPT-XL | 27.44 | 18.92 | 98.7 | 1.370 |"

    # CSV: header + 4 rows
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert csv_rows[0] == ar.COLUMNS
    assert [r[0] for r in csv_rows[1:]] == ["n-gram", "LSTM", "GPT-L", "GPT-XL"]
    assert csv_rows[1][1:3] == ["–", "–"]

    # LaTeX: booktabs rules and formatted numbers
    tex_text = out_tex.read_text(encoding="utf-8")
    assert r"\toprule" in tex_text
    assert r"\midrule" in tex_text
    assert r"\bottomrule" in tex_text
    assert r"n-gram & – & – & 330.3 & 1.744 \\" in tex_text
    assert r"GPT-XL & 27.44 & 18.92 & 98.7 & 1.370 \\" in tex_text


def test_missing_ngram_leaves_three_rows(tmp_path: Path, capsys) -> None:
    res_dir = _make_fake_results(tmp_path, include_ngram=False)
    out_md = tmp_path / "table1.md"
    out_csv = tmp_path / "table1.csv"
    out_tex = tmp_path / "table1.tex"

    rows, warnings = ar.aggregate_results(res_dir, out_md, out_csv, out_tex)
    assert warnings == []
    assert [r.label for r in rows] == ["LSTM", "GPT-L", "GPT-XL"]

    captured = capsys.readouterr()
    assert captured.err == ""

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert len(csv_rows) == 4  # header + 3 rows
    assert [r[0] for r in csv_rows[1:]] == ["LSTM", "GPT-L", "GPT-XL"]


def test_mismatched_target_tokens_warns_and_marks_row(tmp_path: Path, capsys) -> None:
    res_dir = _make_fake_results(tmp_path, gpt_xl_target_tokens=99999)
    out_md = tmp_path / "table1.md"
    out_csv = tmp_path / "table1.csv"
    out_tex = tmp_path / "table1.tex"

    rows, warnings = ar.aggregate_results(res_dir, out_md, out_csv, out_tex)
    captured = capsys.readouterr()

    assert len(warnings) == 1
    assert "CẢNH BÁO" in captured.err
    assert "GPT-XL" in captured.err
    assert "99999" in captured.err
    assert "100000" in captured.err

    inconsistent_labels = [r.label for r in rows if r.inconsistent]
    assert inconsistent_labels == ["GPT-XL"]

    md_text = out_md.read_text(encoding="utf-8")
    assert "| GPT-XL* |" in md_text
    assert "| GPT-L |" in md_text

    tex_text = out_tex.read_text(encoding="utf-8")
    assert r"GPT-XL* & 27.44 & 18.92 & 98.7 & 1.370 \\" in tex_text
