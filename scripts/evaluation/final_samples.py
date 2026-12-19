"""Generate matched continuations and resumable per-model sample files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from generate import generate
from scripts.evaluation.common_bpb import load_model_and_tokenizer
from scripts.evaluation.final_evidence import SFT, STUDY, XL_DATA, read_json, sha256, verified_paths, verify_file
from scripts.evaluation.metrics_gen import compute_group_metrics, load_samples_jsonl
from scripts.evaluation.run_sampling_grid import job_seed

SETTINGS_RQ1 = {"greedy": {"greedy": True}, "topp0.95": {"top_p": 0.95}}
SETTINGS_RQ3 = SETTINGS_RQ1 | {
    "t0.8": {"temperature": 0.8},
    "topk50": {"top_k": 50},
    "anti_repeat": {"temperature": 0.7, "top_k": 40, "top_p": 0.9,
                    "repetition_penalty": 1.15, "no_repeat_ngram_size": 3},
}

SETTINGS_DEEP_SWEEP = {
    "greedy": SETTINGS_RQ1["greedy"],
    "t0.5": {"temperature": 0.5},
    "t0.8": SETTINGS_RQ3["t0.8"],
    "t1.2": {"temperature": 1.2},
    "topk10": {"top_k": 10},
    "topk40": {"top_k": 40},
    "topp0.9": {"top_p": 0.9},
    "topp0.95": SETTINGS_RQ1["topp0.95"],
    "anti_repeat": SETTINGS_RQ3["anti_repeat"],
}


def continuation(tok, new_ids, eos):
    if eos in new_ids:
        new_ids = new_ids[:new_ids.index(eos)]
    return tok.decode(new_ids)


def row_key(row):
    return row["setting"], row["prompt_id"], row["sample_idx"]


def check_pairs(rows: list[dict], ids: set[str], expected: set[tuple]) -> None:
    seen = set()
    for row in rows:
        key = row["model"], row_key(row)
        if key in seen:
            raise ValueError(f"duplicate sample: {key}")
        seen.add(key)
    if seen != {(model, key) for model in ids for key in expected}:
        raise ValueError("Sample keys differ from the matched decoding grid")


def expected_short(root, key):
    study = root / STUDY
    metrics = read_json(study / "evaluation/step_05000" / f"{key}.json")
    ckpt = study / key / "train/step_05000.pt"
    tokenizer = root / XL_DATA / "tokenizer.json"
    verify_file(ckpt, metrics["checkpoint_sha256"], key)
    verify_file(tokenizer, metrics["tokenizer_sha256"], "tokenizer")
    return ckpt, tokenizer


def build_grid(prompts, settings, budget, draws, rq3):
    return {
        (name, prompt["id"], i): {
            "prompt": prompt["text"], "decoding": config, "max_new_tokens": budget,
            "seed": 42 + i if rq3 else job_seed(name, prompt["id"], i),
        }
        for name, config in settings.items() for prompt in prompts
        for i in range(1 if name == "greedy" else draws)
    }


def check_cached_row(row, job, checkpoint_sha256):
    for key in ("prompt", "seed", "max_new_tokens"):
        if row.get(key) != job[key]:
            raise ValueError(f"Cached sample differs on {key}")
    if row.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Cached sample differs on checkpoint SHA-256")
    if not isinstance(row.get("text"), str) or not 0 <= row["new_tokens"] <= job["max_new_tokens"]:
        raise ValueError("Invalid cached continuation")


def sample_model(key, paths, grid, out, device):
    ckpt, tokenizer = paths
    signature = {
        "checkpoint_sha256": sha256(ckpt), "tokenizer_sha256": sha256(tokenizer),
        "grid_sha256": hashlib.sha256(json.dumps(list(grid.items()), ensure_ascii=False).encode()).hexdigest(),
        "device": device,
    }
    sidecar = out.with_suffix(".json")
    if sidecar.exists():
        if read_json(sidecar) != signature:
            raise ValueError(f"Resume inputs differ for {out}")
    elif out.exists():
        raise ValueError(f"No signature for existing {out}")
    else:
        sidecar.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    current = load_samples_jsonl(out) if out.exists() else []
    done = {row_key(row) for row in current}
    if len(done) != len(current) or not done <= grid.keys() or any(row["model"] != key for row in current):
        raise ValueError(f"Invalid resume samples: {out}")
    for row in current:
        check_cached_row(row, grid[row_key(row)], signature["checkpoint_sha256"])
    if done == grid.keys():
        return current
    model, meta, tok = load_model_and_tokenizer(ckpt, tokenizer, device)
    block = int(meta["config"]["model"]["block_size"])
    with out.open("a", encoding="utf-8") as stream:
        for (name, prompt_id, index), job in grid.items():
            if (name, prompt_id, index) in done:
                continue
            ids = generate(model, tok.encode(job["prompt"]).ids, job["max_new_tokens"], block,
                           eos_id=0, seed=job["seed"], device=device, **job["decoding"])
            row = {
                "model": key, "setting": name, "prompt_id": prompt_id, "sample_idx": index,
                "seed": job["seed"], "prompt": job["prompt"], "text": continuation(tok, ids, 0),
                "ended_eos": 0 in ids, "new_tokens": ids.index(0) if 0 in ids else len(ids),
                "max_new_tokens": job["max_new_tokens"],
                "checkpoint_sha256": signature["checkpoint_sha256"],
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            current.append(row)
            if len(current) % 20 == 0:
                print(f"{key}: {len(current)}/{len(grid)}", flush=True)
    return current


def run_grid(root, out, prompts, rq, device, enhanced=False):
    if rq == "rq1":
        grid = build_grid(prompts, SETTINGS_RQ1, 120, 5, False)
        keys = ("lstm_s42", "gpt_l_s42", "gpt_xl_s42")
        source = root / STUDY / "ngram/samples.jsonl"
        rows = [{**row, "source_sha256": sha256(source)} for row in load_samples_jsonl(source)]
        bigram = read_json(root / STUDY / "ngram/test.json")
        if any(row.get("order") != bigram["order"] or row.get("k") != bigram["k"]
               or not 0 <= row["new_tokens"] <= 120 for row in rows):
            raise ValueError("Bigram settings or length differ from the frozen experiment")
        paths = {key: expected_short(root, key) for key in keys}
    else:
        grid = build_grid(prompts, SETTINGS_RQ3, 90, 2, True)
        rows = []
        paths = {}
        candidate = "xl_enhanced" if enhanced else "gpt_deep_27m"
        for key in ("xl_rope_140m", candidate):
            try:
                paths[key] = verified_paths(key, root)
            except FileNotFoundError as error:
                if key == "xl_rope_140m" or enhanced:
                    raise
                print(f"{key}: waiting for {error.filename or error}", flush=True)
    for key, pair in paths.items():
        rows.extend(sample_model(key, pair, grid, out / f"{rq}_{key}.jsonl", device))
    keys = set(paths) | ({"ngram"} if rq == "rq1" else set())
    check_pairs(rows, keys, set(grid))
    if rq == "rq3" and enhanced:
        rows = [dict(row, model="deep_6x512") if row["model"] == "xl_enhanced" else row for row in rows]
    return rows


def summarize_qa(rows):
    summary = {}
    for model in sorted({row["model"] for row in rows}):
        group = [row for row in rows if row["model"] == model]
        counts = dict(samples=len(group), independent_samples=0, ended_eos=0,
                      clean_format=0, repeats_4gram=0, empty=0)
        for row in group:
            answer = row["text"].strip()
            folded = answer.casefold()
            words = folded.split()
            grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
            counts["independent_samples"] += row["identical_qa_train_prompt"] is False
            counts["ended_eos"] += row["ended_eos"]
            counts["clean_format"] += bool(answer) and all(
                marker not in folded for marker in ("###", "câu hỏi:", "trả lời:")
            )
            counts["repeats_4gram"] += len(set(grams)) != len(grams)
            counts["empty"] += not answer
        summary[model] = counts
    return summary


def run_qa(root, out, device, qa_file=None, qa_sha=None, *, enhanced=False, preservation=False):
    from tokenizers import Tokenizer

    source = Path(__file__).resolve().parents[2] / "prompts/sft_questions.tsv"
    with source.open(encoding="utf-8", newline="") as stream:
        questions = list(csv.DictReader(stream, delimiter="\t"))
    hanoi = "Hà Nội là thủ đô của nước nào?"
    if hanoi not in {q["prompt"] for q in questions}:
        questions.append({"prompt": hanoi, "reference": "Việt Nam"})
    models = (("xl_sft_preservation",) if preservation else
              ("xl_enhanced", "xl_sft_zero", "xl_sft_replay18") if enhanced else
              ("gpt_deep_27m", "gpt_deep_27m_sft"))
    paths = {key: verified_paths(key, root) for key in models}
    zero_key = "gpt_deep_27m_sft_zero"
    if not enhanced and not preservation:
        try:
            paths[zero_key] = verified_paths(zero_key, root)
        except FileNotFoundError:
            pass
    grid = {
        ("greedy", i, 0): {
            "prompt": f"### Câu hỏi: {q['prompt']}\n### Trả lời:", "decoding": {"greedy": True},
            "max_new_tokens": 90, "seed": 42,
        }
        for i, q in enumerate(questions, 1)
    }
    seen = None
    if qa_file:
        from sft_train import load_frozen_qa

        tok = Tokenizer.from_file(str(paths[models[0]][1]))
        train, validation = load_frozen_qa(qa_file, tok, qa_sha)
        seen = {tuple(x[:next(i for i, token in enumerate(y) if token != -100) + 1]) for x, y in train}
        seen_validation = {tuple(x[:next(i for i, token in enumerate(y) if token != -100) + 1])
                           for x, y in validation}
    rows = []
    for key, path in paths.items():
        generated = sample_model(key, path, grid, out / f"rq4_{key}.jsonl", device)
        for row in generated:
            ref = questions[row["prompt_id"] - 1]
            row["question"] = ref["prompt"]
            row["reference"] = ref["reference"]
            prompt_ids = None if seen is None else tuple(tok.encode(row["prompt"]).ids)
            row["identical_qa_train_prompt"] = None if seen is None else prompt_ids in seen
            row["identical_qa_validation_prompt"] = None if seen is None else prompt_ids in seen_validation
        rows.extend(generated)
    check_pairs(rows, set(paths), set(grid))
    target = out / "rq4_qa.jsonl"
    target.write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    ), encoding="utf-8")
    if enhanced or preservation:
        (out / "rq4_qa_summary.json").write_text(json.dumps({
            "question_file_sha256": sha256(source), "sample_sha256": sha256(target),
            "model_results": summarize_qa(rows),
        }, indent=2) + "\n", encoding="utf-8")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rq", choices=("rq1", "rq3", "rq4", "rq4-enhanced", "rq4-preservation", "both"),
                        default="both")
    parser.add_argument("--deep-sweep", action="store_true",
                        help="Run the nine GPT-Deep decoding configurations at 64 tokens")
    parser.add_argument("--qa-file", type=Path)
    parser.add_argument("--qa-sha256")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--enhanced", action="store_true", help="Use XL-Enhanced for the RQ3 generation comparison")
    args = parser.parse_args()
    if bool(args.qa_file) != bool(args.qa_sha256):
        parser.error("--qa-file and --qa-sha256 must be supplied together")
    root = args.artifact_root.resolve()
    if args.rq in ("rq4-enhanced", "rq4-preservation"):
        if not args.qa_file:
            parser.error(f"{args.rq} requires the frozen QA file and SHA-256")
        preservation = args.rq == "rq4-preservation"
        out = args.out or root / (SFT / "preservation" if preservation else SFT)
        out.mkdir(parents=True, exist_ok=True)
        run_qa(root, out, args.device, args.qa_file, args.qa_sha256,
               enhanced=True, preservation=preservation)
        return
    prompts_file = Path(__file__).resolve().parents[2] / "prompts/prompts_vi.json"
    prompts = read_json(prompts_file)
    if len(prompts) != 20 or len({p["id"] for p in prompts}) != 20:
        raise ValueError("Expected the 20 distinct locked prompts")
    if args.enhanced and not args.out:
        parser.error("--enhanced requires a separate --out directory")
    if args.deep_sweep:
        if args.out is None:
            parser.error("--deep-sweep requires an explicit --out directory")
        args.out.mkdir(parents=True, exist_ok=True)
        key = "gpt_deep_27m"
        grid = build_grid(prompts, SETTINGS_DEEP_SWEEP, 64, 1, True)
        path = args.out / "deep_sweep_samples.jsonl"
        rows = sample_model(key, verified_paths(key, root), grid, path, args.device)
        check_pairs(rows, {key}, set(grid))
        (args.out / "deep_sweep_metrics.json").write_text(json.dumps({
            "prompt_sha256": sha256(prompts_file), "sample_sha256": sha256(path),
            "results": compute_group_metrics(rows),
        }, indent=2) + "\n", encoding="utf-8")
        return
    out = args.out or root / "runs/final_two_stage"
    out.mkdir(parents=True, exist_ok=True)
    if args.rq == "rq4":
        run_qa(root, out, args.device, args.qa_file, args.qa_sha256)
        return
    rqs = ("rq1", "rq3") if args.rq == "both" else (args.rq,)
    for rq in rqs:
        rows = run_grid(root, out, prompts, rq, args.device, enhanced=args.enhanced)
        data = out / f"{rq}_samples.jsonl"
        pending = data.with_suffix(".tmp")
        pending.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8")
        pending.replace(data)
        metrics = compute_group_metrics(rows)
        for metric in metrics:
            group = [r for r in rows if (r["model"], r["setting"]) == (metric["model"], metric["setting"])]
            metric["below_4_syllables"] = sum(len(row["text"].split()) < 4 for row in group)
            metric["ended_eos"] = (sum(row["ended_eos"] for row in group)
                                    if all("ended_eos" in row for row in group) else None)
        report = out / f"{rq}_gen_metrics.json"
        report.write_text(json.dumps({
            "prompt_sha256": sha256(prompts_file), "sample_sha256": sha256(data),
            "matched_models": sorted({r["model"] for r in rows}), "results": metrics,
        }, indent=2) + "\n", encoding="utf-8")
    sample_files = [out / f"{rq}_samples.jsonl" for rq in ("rq1", "rq3")]
    (out / "samples.jsonl").write_text("".join(
        json.dumps({"rq": f.stem.split("_")[0], **row}, ensure_ascii=False) + "\n"
        for f in sample_files if f.exists() for row in load_samples_jsonl(f)
    ), encoding="utf-8")
    (out / "gen_metrics.json").write_text(json.dumps({
        rq: read_json(out / f"{rq}_gen_metrics.json")
        for rq in ("rq1", "rq3") if (out / f"{rq}_gen_metrics.json").exists()
    }, indent=2) + "\n", encoding="utf-8")
    if args.enhanced and "rq3" in rqs:
        export = out / "kaggle_results"
        export.mkdir(exist_ok=True)
        measured = read_json(out / "rq3_gen_metrics.json")["results"]
        enhanced_rows = (r for r in load_samples_jsonl(out / "rq3_samples.jsonl") if r["model"] == "deep_6x512")
        (export / "samples.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in enhanced_rows), encoding="utf-8"
        )
        (export / "gen_metrics.json").write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
