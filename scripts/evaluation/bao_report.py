"""Verify the fixed-budget study and export tables for the GPT-Deep report."""
import argparse
import csv
import json
import math
from pathlib import Path

from scripts.evaluation.final_evidence import (
    DEEP, FINAL, MULTIDOMAIN, STUDY, XL_DATA, check_scores, read_json, sha256,
    validate_stage1, validate_stage1_sources, verified_paths, verify_file,
)

STUDY_RUNS = (
    ("baselines", "Bigram", "ngram"),
    ("baselines", "LSTM", "lstm_s42"),
    ("baselines", "GPT-L", "gpt_l_s42"),
    ("baselines", "GPT-XL RoPE", "gpt_xl_s42"),
    ("data_scaling", "10%", "gpt_xl_data_10"),
    ("data_scaling", "30%", "gpt_xl_data_30"),
    ("data_scaling", "100%", "gpt_xl_s42"),
    ("ablation", "RoPE / dropout 0.1", "gpt_xl_s42"),
    ("ablation", "Learned / dropout 0.1", "gpt_xl_position_alt"),
    ("ablation", "RoPE / dropout 0", "gpt_xl_dropout_0"),
    ("ablation", "Historical corpus", "gpt_xl_historical"),
)
DEEP_RUNS = (
    ("gpt_deep_27m", DEEP / "test_metrics_wiki.json", DEEP / "sft_metrics.jsonl", 0),
    ("gpt_deep_27m", DEEP / "test_metrics_mixed.json", DEEP / "sft_metrics.jsonl", 0),
    ("gpt_deep_27m_sft_zero", FINAL / "sft_zero/sft_test_metrics_wiki.json",
     FINAL / "sft_zero/sft_metrics.jsonl", 3),
    ("gpt_deep_27m_sft", DEEP / "sft_test_metrics_wiki.json", DEEP / "sft_metrics.jsonl", 3),
)


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def table_row(section, label, source, row):
    return dict(
        section=section, label=label, source=source.as_posix(),
        split=row["split"], step=row.get("checkpoint_step"), params=row.get("n_params"),
        tokens_seen=row.get("tokens_seen"), source_train_ids=row.get("train_tokens"),
        val_loss=row.get("val_loss"), val_ppl=row.get("val_ppl"),
        loss=row["mean_nll_nats"], ppl=row["perplexity"], bpb=row["bits_per_byte"],
    )


def collect(root, *, check_artifacts=False):
    manifest_file = XL_DATA / "manifest.json"
    study_file = STUDY / "results/summary.json"
    matrix_file = STUDY / "matrix_xl/matrix.json"
    sources = {manifest_file, study_file, matrix_file}
    summary = read_json(root / study_file)
    matrix = read_json(root / matrix_file)
    manifest = read_json(root / manifest_file)
    validate_stage1(summary, matrix, manifest, steps=(5000,))
    validate_stage1_sources(summary, root, steps=(5000,))
    short = summary["5000"]
    if check_artifacts:
        for name in ("train.bin", "val.bin", "test.bin", "tokenizer.json"):
            verify_file(root / XL_DATA / name, manifest["files"][name], name)
    bigram_source = STUDY / "ngram/test.json"
    sources.add(bigram_source)
    rows = []
    for name, score in short["rows"].items():
        result = STUDY / f"evaluation/step_05000/{name}.json"
        log = STUDY / name / "train/metrics.jsonl"
        sources.update((result, log))
        at_budget = next(row for row in json_lines(root / log) if row["step"] == 5000)
        if at_budget["tokens_seen"] != 40_960_000 or at_budget["val_loss"] != score["val_loss"]:
            raise ValueError(f"{name}: validation or budget differs from the log")
        if check_artifacts:
            verify_file(root / STUDY / name / "train/step_05000.pt", score["checkpoint_sha256"], name)
    for section, label, key in STUDY_RUNS:
        result = bigram_source if key == "ngram" else STUDY / f"evaluation/step_05000/{key}.json"
        rows.append(table_row(section, label, result, read_json(root / result)))

    scaling = [dict(point, ppl=math.exp(point["mean_nll"])) for point in short["model_scaling"]]
    deep_manifest_file = DEEP / "manifest.json"
    deep_manifest = read_json(root / deep_manifest_file)
    deep_log = DEEP / "metrics_pretrain.jsonl"
    sources.update((deep_manifest_file, deep_log))
    deep_final = json_lines(root / deep_log)[-1]
    if deep_final["step"] != 30000 or deep_final["tokens_seen"] != 983_040_000:
        raise ValueError("Unexpected budget for GPT-Deep-27M")
    if check_artifacts:
        for key, metadata in deep_manifest["splits"].items():
            verify_file(root / MULTIDOMAIN / f"{key}.bin", metadata["sha256"], key)
        verify_file(root / MULTIDOMAIN / "tokenizer.json", deep_manifest["tokenizer"]["sha256"], "Deep tokenizer")
    recipe_file = FINAL / "sft_zero/frozen_qa_recipe.json"
    recipe = read_json(root / recipe_file)
    sources.add(recipe_file)
    deep_pretrain = read_json(root / DEEP_RUNS[0][1])
    if recipe["initial_checkpoint_sha256"] != deep_pretrain["checkpoint_sha256"] or recipe["replay_ratio"] != 0:
        raise ValueError("SFT 0% has a different parent checkpoint or replay setting")
    if check_artifacts:
        verify_file(root / FINAL / "bao_input/sft_qa_8000.jsonl", recipe["qa_sha256"], "frozen QA")
    for model, result, log, epoch in DEEP_RUNS:
        sources.update((result, log))
        scores = read_json(root / result)
        split = deep_manifest["splits"][scores["split"]]
        check_scores(model, scores, {
            "data_sha256": split["sha256"], "tokenizer_sha256": deep_manifest["tokenizer"]["sha256"],
            "n_params": 27_585_792, "context": 512, "precision": "fp32", "partial": False,
            "target_tokens": split["tokens"] - 1, "utf8_bytes": split["utf8_bytes"],
        })
        if model == "gpt_deep_27m" and scores["checkpoint_sha256"] != deep_pretrain["checkpoint_sha256"]:
            raise ValueError("GPT-Deep test scores do not refer to the same pretrained checkpoint")
        if check_artifacts:
            verified_paths(model, root)
        point = next(row for row in json_lines(root / log) if row["epoch"] == epoch)
        rows.append(table_row("deep", model, result, scores) | {"qa_val_ppl": point["val_ppl"]})
    return rows, scaling, short["scaling_fit"], sources


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-artifacts", action="store_true",
                        help="Also verify the full train/test streams and checkpoints")
    parser.add_argument("--plots", action="store_true", help="Also render vector learning and scaling figures")
    args = parser.parse_args()
    rows, scaling, fits, sources = collect(args.artifact_root, check_artifacts=args.check_artifacts)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "report_metrics.csv", rows)
    write_csv(args.out / "model_scaling.csv", scaling)
    write_csv(args.out / "sources.csv", [
        {"path": path.as_posix(), "sha256": sha256(args.artifact_root / path)} for path in sorted(sources)
    ])
    (args.out / "scaling_fit.json").write_text(json.dumps(fits, indent=2) + "\n", encoding="utf-8")
    if args.plots:
        from scripts.evaluation.bao_plots import plot_report

        plot_report(args.artifact_root, args.out, STUDY, DEEP, scaling, fits)
    print(f"{len(rows)} report rows, {len(scaling)} model sizes, {len(sources)} verified sources")


if __name__ == "__main__":
    main()
