"""Train or resume specified XL study jobs and evaluate their common test split."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import yaml

from scripts.evaluation.final_evidence import read_json, sha256, verify_file
from scripts.xl_v2.matrix import MILESTONES, TOKENS_PER_STEP


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


@contextmanager
def lock_file(path, wait_for_owner=False):
    with path.open("a+b") as stream:
        if sys.platform == "win32":
            import msvcrt

            stream.seek(0)
            mode = msvcrt.LK_LOCK if wait_for_owner else msvcrt.LK_NBLCK
            msvcrt.locking(stream.fileno(), mode, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_EX | (0 if wait_for_owner else fcntl.LOCK_NB)
            fcntl.flock(stream, mode)
        yield


def check_checkpoint(path, config, target=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "training"):
        if state["config"][key] != config[key]:
            raise ValueError(f"{path}: mismatched {key}")
    for key, file in config["data"].items():
        verify_file(Path(file), state["fingerprints"].get(key), key)
    step = state["step"]
    if target is not None and step != target:
        raise ValueError(f"{path}: expected step {target}, got {step}")
    if sum(state["tokens_by_domain"]) != step * TOKENS_PER_STEP:
        raise ValueError(f"{path}: inconsistent token count")
    return step


def train_eval(config_file, out, test_data, target, device, splits=("test",)):
    repo = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    run = out / "train"
    last = run / "last.pt"
    milestone = run / f"step_{target:05d}.pt"
    out.mkdir(parents=True, exist_ok=True)
    with lock_file(out / "worker.lock"):
        if not milestone.exists():
            step = check_checkpoint(last, config) if last.exists() else 0
            if step > target:
                raise ValueError(f"Checkpoint passed requested milestone {target}")
            if step < target:
                command = [sys.executable, "-X", "utf8", "-u", str(repo / "train.py"),
                           "--config", str(config_file), "--run-dir", str(run),
                           "--stop-after", str(target), "--device", device]
                if step:
                    command.append("--resume")
                with (out / "console.log").open("a", encoding="utf-8") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode and result.returncode not in (0xC0000409, -1073740791):
                    result.check_returncode()
            check_checkpoint(last, config, target)
            pending = milestone.with_suffix(".partial")
            shutil.copyfile(last, pending)
            pending.replace(milestone)
        check_checkpoint(milestone, config, target)
        results = {}
        for split in splits:
            path = out / f"{split}_{target:05d}.json"
            if not path.exists():
                subprocess.run([sys.executable, "-X", "utf8", str(repo / "evaluate.py"),
                                "--checkpoint", str(milestone), "--data-dir", str(test_data),
                                "--train-file", config["data"]["train"], "--split", split,
                                "--name", out.name, "--device", device, "--out", str(path),
                                "--batch-size", "16"], check=True)
            row = read_json(path)
            meta = read_json(test_data / "manifest.json")
            if (row["checkpoint_sha256"] != sha256(milestone) or row["checkpoint_step"] != target
                    or row["data_sha256"] != meta["splits"][split]["sha256"]
                    or row["target_tokens"] != meta["splits"][split]["tokens"] - 1
                    or row["tokenizer_sha256"] != meta["tokenizer"]["sha256"]
                    or row["precision"] != "fp32" or row["partial"]):
                raise ValueError(f"{path}: inconsistent full test scores")
            results[split] = row
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--matrix", type=Path)
    choice.add_argument("--config", type=Path)
    parser.add_argument("--jobs", nargs="+", help="Matrix IDs. Defaults to all matrix jobs")
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int, choices=MILESTONES, default=5000)
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.config:
        if args.jobs:
            parser.error("--jobs requires --matrix")
        train_eval(args.config, args.out, args.test_data, args.step, args.device, args.splits)
    else:
        rows = {row["id"]: row for row in read_json(args.matrix)["runs"]}
        for key in args.jobs or rows:
            row = rows[key]
            config = args.matrix.parent / row["config_file"]
            verify_file(config, row["config_sha256"], key)
            log(f"{key}: target step {args.step}")
            train_eval(config, args.out / key, args.test_data, args.step, args.device, args.splits)


if __name__ == "__main__":
    main()
