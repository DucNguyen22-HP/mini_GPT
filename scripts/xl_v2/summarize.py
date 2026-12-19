"""Generate validation and test tables for a reproduced XL study."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.evaluation.final_evidence import check_scores, read_json, verify_file
from scripts.scaling.scaling_fit import bootstrap_exponent, fit_power_law, fit_power_law_offset
from scripts.xl_v2.matrix import MILESTONES, TOKENS_PER_STEP


def train_stats(path, step, val_bytes):
    trace = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    final = next(row for row in trace if row["step"] == step)
    if final["tokens_seen"] != step * TOKENS_PER_STEP:
        raise ValueError(f"Incorrect token count at {step}: {path}")
    loss = final["val_loss"]
    recent_train = mean(row["train_loss"] for row in trace if step - 200 <= row["step"] <= step)
    seconds = sum((row["step"] - previous) * TOKENS_PER_STEP / row["tokens_per_second"]
                  for previous, row in zip([0] + [r["step"] for r in trace], trace)
                  if row["step"] <= step and row.get("tokens_per_second", 0) > 0)
    return dict(val_loss=loss, val_ppl=math.exp(loss), val_bpb=loss * final["val_tokens"] / (val_bytes * math.log(2)),
                tail_train_loss=recent_train, train_val_gap=loss - recent_train, measured_loop_seconds=seconds)


def model_scaling(rows):
    points, samples = [], {}
    for size in ("xs", "s", "m", "l", "xl"):
        records = [row for key, row in rows.items() if key.startswith(f"gpt_{size}_s")]
        if not records:
            continue
        params = {r["n_params_non_embedding"] for r in records}
        if len(params) != 1:
            raise ValueError(f"Inconsistent parameter count for {size}")
        n = params.pop()
        losses = [r["mean_nll_nats"] for r in records]
        points.append(dict(size=size, n_params_non_embedding=n, n_seeds=len(records),
                           planned_seeds=3 if size in ("xs", "s", "m") else 1,
                           mean_nll=mean(losses), std_nll=stdev(losses) if len(records) > 1 else None))
        samples[size.upper()] = [dict(r, N=n) for r in records]
    fits = {}
    if len(points) == 5 and all(p["n_seeds"] == p["planned_seeds"] for p in points):
        x, y = [p["n_params_non_embedding"] for p in points], [p["mean_nll"] for p in points]
        fits = dict(power_law=fit_power_law(x, y), offset_fit=fit_power_law_offset(x, y),
                    seed_bootstrap=bootstrap_exponent(samples))
    return points, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--bigram", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.test_data / "manifest.json")
    test = manifest["splits"]["test"]
    common = dict(tokenizer_sha256=manifest["tokenizer"]["sha256"], data_sha256=test["sha256"],
                  target_tokens=test["tokens"] - 1, utf8_bytes=test["utf8_bytes"])
    bigram = read_json(args.bigram)
    check_scores("Bigram", bigram, common)
    summary = dict(tokenizer_sha256=common["tokenizer_sha256"], test_sha256=common["data_sha256"], ngram=bigram)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = read_json(args.matrix)["runs"]
    for step in MILESTONES:
        rows, missing = {}, []
        evaluation = args.out / "evaluation" / f"step_{step:05d}"
        evaluation.mkdir(parents=True)
        for job in jobs:
            name = job["id"]
            run = args.runs / name
            raw = run / f"test_{step:05d}.json"
            if not raw.is_file():
                missing.append(name)
                continue
            row = read_json(raw)
            check_scores(name, row, common | dict(checkpoint_step=step, partial=False, precision="fp32"))
            checkpoint = run / "train" / f"step_{step:05d}.pt"
            verify_file(checkpoint, row["checkpoint_sha256"], name)
            validation = train_stats(run / "train/metrics.jsonl", step, manifest["splits"]["val"]["utf8_bytes"])
            row.update(validation, run_id=name, corpus=job["corpus"], seed=job["training"]["seed"],
                       tokens_seen=step * TOKENS_PER_STEP)
            rows[name] = row
            (evaluation / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        summary[str(step)] = {"rows": rows, "missing": missing}
        if step == 5000:
            points, fits = model_scaling(rows)
            summary[str(step)].update(model_scaling=points, scaling_fit=fits)
        if rows:
            fields = ("run_id", "seed", "corpus", "n_params", "n_params_non_embedding", "tokens_seen",
                      "tail_train_loss", "val_loss", "val_ppl", "mean_nll_nats", "perplexity",
                      "bits_per_byte", "train_val_gap", "measured_loop_seconds")
            with (args.out / f"step_{step:05d}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows.values())
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
