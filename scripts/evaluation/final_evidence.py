"""Validate the frozen XL study and render its report tables."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

STUDY = Path("runs/xl_v2/rebuild_xl")
XL_DATA = Path("runs/xl_v2/data_candidate_03")
DEEP = Path("runs/gpt_deep_27m")
FINAL = Path("runs/final_two_stage")
KAGGLE = FINAL / "deep_6x512/kaggle_results"
SFT = FINAL / "sft_6x512"
MULTIDOMAIN = Path("data/processed_multidomain")

MODEL_FILES = {
    "xl_enhanced": (KAGGLE / "best.pt", MULTIDOMAIN / "tokenizer.json", KAGGLE / "test_wiki.json", 30000),
    "xl_sft_zero": (SFT / "zero/best.pt", MULTIDOMAIN / "tokenizer.json",
                    SFT / "zero/sft_test_metrics_wiki.json", 31446),
    "xl_sft_replay18": (SFT / "replay18/best.pt", MULTIDOMAIN / "tokenizer.json",
                        SFT / "replay18/sft_test_metrics_wiki.json", 31704),
    "xl_sft_preservation": (SFT / "preservation/best.pt", MULTIDOMAIN / "tokenizer.json",
                           SFT / "preservation/test_wiki.json", 31704),
    "xl_rope_5000": (STUDY / "gpt_xl_s42/train/step_05000.pt", XL_DATA / "tokenizer.json",
                     STUDY / "evaluation/step_05000/gpt_xl_s42.json", 5000),
    "gpt_deep_27m_sft_zero": (FINAL / "sft_zero/best_deep_27m_sft.pt", DEEP / "tokenizer.json",
                             FINAL / "sft_zero/sft_test_metrics_wiki.json", 31446),
    "lstm_rebuilt": (STUDY / "lstm_s42/train/step_05000.pt", XL_DATA / "tokenizer.json",
                     STUDY / "evaluation/step_05000/lstm_s42.json", 5000),
    "xl_rope_140m": (STUDY / "gpt_xl_s42/train/step_17090.pt", XL_DATA / "tokenizer.json",
                     STUDY / "evaluation/step_17090/gpt_xl_s42.json", 17090),
    "gpt_deep_27m": (DEEP / "best_deep_27m.pt", DEEP / "tokenizer.json",
                    DEEP / "test_metrics_wiki.json", 30000),
    "gpt_deep_27m_sft": (DEEP / "best_deep_27m_sft.pt", DEEP / "tokenizer.json",
                        DEEP / "sft_test_metrics_wiki.json", 31704),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected, label):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError(f"{label}: missing or malformed SHA-256")
    if sha256(path) != expected:
        raise ValueError(f"{label}: SHA-256 mismatch for {path}")


def verified_paths(model_id: str, root: Path = Path.cwd()) -> tuple[Path, Path]:
    checkpoint, tokenizer, metrics, step = MODEL_FILES[model_id]
    for path in (checkpoint, tokenizer, metrics):
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    row = read_json(root / metrics)
    if row.get("checkpoint_step") != step:
        raise ValueError(f"{model_id}: invalid checkpoint step in {metrics}")
    if model_id.startswith("gpt_deep"):
        deep = read_json(root / DEEP / "manifest.json")
        if row["tokenizer_sha256"] != deep["tokenizer"]["sha256"]:
            raise ValueError(f"{model_id}: tokenizer disagrees with manifest")
    verify_file(root / tokenizer, row["tokenizer_sha256"], "tokenizer")
    verify_file(root / checkpoint, row["checkpoint_sha256"], "checkpoint")
    return root / checkpoint, root / tokenizer


def validate_stage1(summary: dict, matrix: dict, manifest: dict, *, steps=(5000, 17090)) -> None:
    jobs = {row["id"]: row for row in matrix["runs"]}
    short = summary["5000"]
    if len(jobs) != 17 or set(short["rows"]) != set(jobs) or short["missing"]:
        mismatches = sorted(set(jobs) ^ set(short["rows"]) | set(short["missing"]))
        raise ValueError(f"Expected 17 matching runs at step 5000: {mismatches}")
    if 17090 in steps and not {"gpt_xl_s42", "gpt_xl_historical"} <= summary["17090"]["rows"].keys():
        raise ValueError("Missing the two preserved XL runs at step 17090")
    counts = [(p["size"], p["n_seeds"]) for p in short["model_scaling"]]
    if counts != [("xs", 3), ("s", 3), ("m", 3), ("l", 1), ("xl", 1)]:
        raise ValueError(f"Unexpected seed counts: {counts}")
    common = {
        "data_sha256": manifest["files"]["test.bin"],
        "tokenizer_sha256": manifest["files"]["tokenizer.json"],
        "target_tokens": 1_174_250, "utf8_bytes": 5_678_413,
    }
    check_scores("ngram", summary["ngram"], common)
    for step in steps:
        for key, row in summary[str(step)]["rows"].items():
            checks = common | {
                "run_id": key, "checkpoint_step": step, "tokens_seen": step * 8192,
                "corpus": jobs[key]["corpus"], "seed": jobs[key]["training"]["seed"],
                "partial": False, "precision": "fp32",
            }
            check_scores(key, row, checks)


def validate_stage1_sources(summary: dict, root: Path, *, steps=(5000, 17090)) -> None:
    if "ngram" in summary and read_json(root / STUDY / "ngram/test.json") != summary["ngram"]:
        raise ValueError("n-gram summary differs from source")
    for step in steps:
        for key, row in summary[str(step)]["rows"].items():
            source = root / STUDY / f"evaluation/step_{step:05d}/{key}.json"
            if read_json(source) != row:
                raise ValueError(f"{key}: summary differs from source {source}")


def check_scores(key, row, checks):
    for field, expected in checks.items():
        if row.get(field) != expected:
            raise ValueError(f"{key}: {field} differs")
    loss = row["mean_nll_nats"]
    bpb = loss * row["target_tokens"] / (row["utf8_bytes"] * math.log(2))
    if not (loss > 0 and math.isclose(row["perplexity"], math.exp(loss), rel_tol=1e-10)
            and math.isclose(row["bits_per_byte"], bpb, rel_tol=1e-10)):
        raise ValueError(f"{key}: inconsistent NLL/PPL/BPB")


def number(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",")


def render_tables(summary: dict, matrix: dict) -> str:
    short = summary["5000"]["rows"]
    long = summary["17090"]["rows"]
    groups = [
        ("rqfamily", [
            ("Bigram Add-$k$", summary["ngram"]), ("LSTM", short["lstm_s42"]),
            ("GPT-L", short["gpt_l_s42"]), ("GPT-XL RoPE", short["gpt_xl_s42"]),
        ]),
        ("rqdata", [
            ("10\\%", short["gpt_xl_data_10"]), ("30\\%", short["gpt_xl_data_30"]),
            ("100\\%", short["gpt_xl_s42"]),
        ]),
        ("rqablation", [
            ("RoPE", short["gpt_xl_s42"]), ("Vị trí học được", short["gpt_xl_position_alt"]),
            ("Dropout 0", short["gpt_xl_dropout_0"]), ("Corpus cũ", short["gpt_xl_historical"]),
            ("RoPE 140M", long["gpt_xl_s42"]), ("Corpus cũ 140M", long["gpt_xl_historical"]),
        ]),
    ]
    out = ["% Generated by scripts.evaluation.final_evidence"]
    for name, rows in groups:
        out += [rf"\newcommand{{\{name}}}{{%", r"\begin{tabular}{lrrr}",
                r"\toprule Cấu hình & NLL & PPL & BPB \\ \midrule"]
        for label, row in rows:
            out.append(f"{label} & {number(row['mean_nll_nats'], 3)} & {number(row['perplexity'])} & "
                       f"{number(row['bits_per_byte'], 3)} " + r"\\")
        out += [r"\bottomrule", r"\end{tabular}}"]
    out += [r"\newcommand{\rqmodel}{%", r"\begin{tabular}{lrrrr}",
            r"\toprule Cỡ & Seed & NLL & SD & PPL \\ \midrule"]
    for point in summary["5000"]["model_scaling"]:
        deviation = point["std_nll"]
        loss = point["mean_nll"]
        out.append(f"{point['size'].upper()} & {point['n_seeds']} & {number(loss, 3)} & "
                   f"{number(deviation, 3) if deviation is not None else '--'} & "
                   f"{number(math.exp(loss))} " + r"\\")
    out += [r"\bottomrule", r"\end{tabular}}"]
    return "\n".join(out) + "\n"


def validate_evidence(records: list[dict], root: Path = Path.cwd()) -> None:
    cached = {}
    for record in records:
        required = {"source", "sha256", "split", "metric", "model", "step", "value"}
        if required - record.keys() or not all(record[key] for key in ("split", "metric", "model")):
            raise ValueError("Incomplete evidence record")
        path = (root / record["source"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or external evidence source: {path}")
        if path not in cached:
            cached[path] = sha256(path), read_json(path)
        digest, source = cached[path]
        if record["sha256"] != digest:
            raise ValueError(f"Evidence source SHA-256 changed: {path}")
        for key in record.get("keys", []):
            source = source[key]
        if source.get(record["metric"]) != record["value"]:
            raise ValueError(f"Evidence value differs from source: {path} {record['metric']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("report/two_stage/legacy_tables.tex"))
    args = parser.parse_args()
    root = args.artifact_root.resolve()
    manifest = read_json(root / XL_DATA / "manifest.json")
    for name in ("test.bin", "tokenizer.json"):
        verify_file(root / XL_DATA / name, manifest["files"][name], name)
    summary = read_json(root / STUDY / "results/summary.json")
    matrix = read_json(root / STUDY / "matrix_xl/matrix.json")
    validate_stage1(summary, matrix, manifest)
    validate_stage1_sources(summary, root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(render_tables(summary, matrix), encoding="utf-8")
    temp.replace(args.out)
    print(f"17 short and {len(summary['17090']['rows'])} long runs validated: {args.out}")


if __name__ == "__main__":
    main()
