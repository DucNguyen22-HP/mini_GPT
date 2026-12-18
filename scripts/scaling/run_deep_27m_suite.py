"""
Pipeline điều phối trọn bộ thí nghiệm thống nhất cho GPT-Deep-27M (11 GPU runs + Bigram CPU + SFT 0% Replay):
  Thứ tự ưu tiên (chạy qua đêm trên Kaggle 2x T4 hoặc local):
    1. prepare       -> tải & tiền xử lý corpus đa nguồn 310M tokens (nếu chưa có)
    2. subsets       -> tạo tập con lồng nhau 10% ⊂ 30% ⊂ 100% giữ tỷ lệ Wiki/FineWeb-2 + *_offsets.npy
    3. bigram        -> Baseline Bigram Add-k trên CPU (val sweep k in {0.1, 0.01, 0.001})
    4. anchor        -> Run 6: GPT-Deep-27M 100% (12x384, RoPE, 5k steps = 163.84M tokens)
    5. model_scaling -> Run 1..5: LSTM (2x640) + GPT XS (2x128), S (4x192), M (6x256), L (6x384)
    6. data_scaling  -> Run 7..8: GPT-Deep-27M 10% & 30% (giữ nguyên 5k steps = 163.84M tokens)
    7. ablation_core -> Run 9..10: Learned Positional & Dropout 0.1
    8. sft_ablation  -> SFT 0% replay từ runs/gpt_deep_27m/best_deep_27m.pt (30k steps)
    9. ablation_xl   -> Run 11: GPT-XL 6x512 (8H, RoPE, ~27.3M params)
   10. eval          -> Đánh giá FP32 trên test_wiki và test (mixed) cho các checkpoint đã có
   11. analyze       -> Tổng hợp summary.json, summary.md, tables.tex và vẽ 3 biểu đồ .pdf/.png

Ví dụ:
  python scripts/scaling/run_deep_27m_suite.py --dry-run --nproc 2
  python scripts/scaling/run_deep_27m_suite.py --stages all --nproc 2 --device cuda --eval-after-each
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data.make_data_subsets import (
    format_fraction_tag,
    load_doc_spans,
    select_nested_doc_indices,
    sha256_doc_indices,
    sha256_file,
)


ALL_STAGES: tuple[str, ...] = (
    "prepare",
    "subsets",
    "bigram",
    "anchor",
    "model_scaling",
    "data_scaling",
    "ablation_core",
    "sft_ablation",
    "ablation_xl",
    "eval",
    "analyze",
)

STAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "ablation": ("ablation_core", "ablation_xl"),
}

GPU_STAGES: tuple[str, ...] = (
    "anchor",
    "model_scaling",
    "data_scaling",
    "ablation_core",
    "ablation_xl",
)


@dataclass(frozen=True)
class SuiteExperiment:
    name: str
    stage: str
    config_filename: str
    label: str
    subset_rel_train: str | None = None


SUITE_EXPERIMENTS: tuple[SuiteExperiment, ...] = (
    # Ưu tiên 1: Anchor đối chứng trung tâm (Run 6)
    SuiteExperiment("scale_27m", "anchor", "scale_27m.yaml", "Deep-27M (12x384)"),
    # Ưu tiên 2: Baseline LSTM + Model Scaling (Run 1..5)
    SuiteExperiment("baseline_lstm", "model_scaling", "baseline_lstm.yaml", "LSTM (2x640)"),
    SuiteExperiment("scale_xs", "model_scaling", "scale_xs.yaml", "XS (2x128)"),
    SuiteExperiment("scale_s", "model_scaling", "scale_s.yaml", "S (4x192)"),
    SuiteExperiment("scale_m", "model_scaling", "scale_m.yaml", "M (6x256)"),
    SuiteExperiment("scale_l", "model_scaling", "scale_l.yaml", "L (6x384)"),
    # Ưu tiên 3: Data Scaling (Run 7..8; mốc 100% dùng chung scale_27m)
    SuiteExperiment(
        "data_10",
        "data_scaling",
        "data_10.yaml",
        "Deep-27M (10% data)",
        subset_rel_train="subsets/train_10.bin",
    ),
    SuiteExperiment(
        "data_30",
        "data_scaling",
        "data_30.yaml",
        "Deep-27M (30% data)",
        subset_rel_train="subsets/train_30.bin",
    ),
    # Ưu tiên 4: Ablation cốt lõi (Run 9..10)
    SuiteExperiment("abl_learned_pos", "ablation_core", "abl_learned_pos.yaml", "Learned Pos"),
    SuiteExperiment("abl_dropout_01", "ablation_core", "abl_dropout_01.yaml", "Dropout 0.1"),
    # Ưu tiên 6: Ablation kiến trúc nông-rộng (Run 11)
    SuiteExperiment("abl_wide_6x512", "ablation_xl", "abl_wide_6x512.yaml", "GPT-XL (6x512)"),
)

EXPERIMENT_BY_NAME: dict[str, SuiteExperiment] = {e.name: e for e in SUITE_EXPERIMENTS}


def _last_logged_step(metrics_path: Path) -> int:
    if not metrics_path.exists():
        return 0
    last_step = 0
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                last_step = max(last_step, int(rec.get("step", 0)))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    return last_step


def determine_run_action(run_dir: Path, target_steps: int) -> str:
    """Quyết định trạng thái run: 'skip', 'resume', hoặc 'train'."""
    last_step = _last_logged_step(run_dir / "metrics.jsonl")
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"
    if best_ckpt.exists() and last_step >= target_steps:
        return "skip"
    if last_ckpt.exists() and last_step < target_steps:
        return "resume"
    return "train"


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def select_stratified_nested_doc_indices(
    sources: np.ndarray,
    fractions: tuple[float, ...],
    seed: int = 42,
) -> dict[float, np.ndarray]:
    """
    Chọn chỉ số tài liệu lồng nhau (10% ⊂ 30% ⊂ 100%) theo từng nguồn (0=Wiki, 1=FineWeb-2)
    để bảo toàn tỷ lệ hai nguồn trong mỗi tập con.
    """
    if sources.ndim != 1 or len(sources) == 0:
        raise ValueError("sources phải là mảng 1 chiều không rỗng")
    rng = np.random.default_rng(seed)
    wiki_idx = np.flatnonzero(sources == 0)
    fw_idx = np.flatnonzero(sources == 1)
    other_idx = np.flatnonzero((sources != 0) & (sources != 1))

    wiki_perm = wiki_idx[rng.permutation(len(wiki_idx))] if len(wiki_idx) else wiki_idx
    fw_perm = fw_idx[rng.permutation(len(fw_idx))] if len(fw_idx) else fw_idx
    other_perm = other_idx[rng.permutation(len(other_idx))] if len(other_idx) else other_idx

    selected: dict[float, np.ndarray] = {}
    for frac in sorted(fractions):
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"Fraction phải nằm trong (0, 1], nhận {frac}")
        parts: list[np.ndarray] = []
        if len(wiki_perm):
            k_w = max(1, min(len(wiki_perm), int(round(len(wiki_perm) * frac))))
            parts.append(wiki_perm[:k_w])
        if len(fw_perm):
            k_f = max(1, min(len(fw_perm), int(round(len(fw_perm) * frac))))
            parts.append(fw_perm[:k_f])
        if len(other_perm):
            k_o = max(1, min(len(other_perm), int(round(len(other_perm) * frac))))
            parts.append(other_perm[:k_o])
        combined = np.sort(np.concatenate(parts))
        selected[frac] = combined
    return selected


def build_multidomain_subsets(
    data_dir: Path,
    fractions: tuple[float, ...] = (0.1, 0.3),
    seed: int = 42,
    force: bool = False,
) -> Path:
    """
    Tạo nested document subsets (mặc định 10% và 30%) từ train.bin + train_offsets.npy.
    Nếu có train_sources.npy thì chọn phân tầng (stratified) theo Wiki/FineWeb-2,
    đồng thời luôn xuất *_offsets.npy để respect_boundaries=true hoạt động đúng.
    """
    train_bin = data_dir / "train.bin"
    offsets_path = data_dir / "train_offsets.npy"
    sources_path = data_dir / "train_sources.npy"
    if not train_bin.exists():
        raise FileNotFoundError(f"Thiếu file train.bin tại {train_bin}")
    if not offsets_path.exists():
        raise FileNotFoundError(f"Thiếu file train_offsets.npy tại {offsets_path}")

    subsets_dir = data_dir / "subsets"
    manifest_path = subsets_dir / "manifest.json"
    if not force and manifest_path.exists():
        all_ok = all(
            (subsets_dir / f"train_{format_fraction_tag(frac)}.bin").exists()
            and (subsets_dir / f"train_{format_fraction_tag(frac)}_offsets.npy").exists()
            for frac in fractions
        )
        if all_ok:
            print(f"[SKIP] Subsets đã tồn tại tại {subsets_dir}")
            return manifest_path

    subsets_dir.mkdir(parents=True, exist_ok=True)
    source_tokens = np.memmap(train_bin, dtype=np.uint16, mode="r")
    spans = load_doc_spans(offsets_path, len(source_tokens))
    num_docs = len(spans)

    sources: np.ndarray | None = None
    stratified = False
    if sources_path.exists():
        loaded_sources = np.load(sources_path)
        if len(loaded_sources) == num_docs:
            sources = loaded_sources
            stratified = True

    if stratified and sources is not None:
        selected_map = select_stratified_nested_doc_indices(sources, fractions, seed=seed)
    else:
        selected_map = select_nested_doc_indices(num_docs, fractions, seed=seed)

    subsets_info: dict[str, dict] = {}
    for frac in sorted(fractions):
        tag = format_fraction_tag(frac)
        doc_ids = selected_map[frac]
        out_bin = subsets_dir / f"train_{tag}.bin"
        out_offsets = subsets_dir / f"train_{tag}_offsets.npy"

        total_tokens = 0
        new_offsets = np.empty(len(doc_ids), dtype=np.uint64)
        with out_bin.open("wb") as fout:
            for pos, doc_id in enumerate(doc_ids):
                start = int(spans[doc_id, 0])
                end = int(spans[doc_id, 1])
                new_offsets[pos] = total_tokens
                arr = np.asarray(source_tokens[start:end], dtype=np.uint16)
                arr.tofile(fout)
                total_tokens += len(arr)

        np.save(out_offsets, new_offsets)
        entry: dict[str, object] = {
            "fraction": float(frac),
            "tag": tag,
            "file": str(out_bin.relative_to(data_dir)).replace("\\", "/"),
            "offsets_file": str(out_offsets.relative_to(data_dir)).replace("\\", "/"),
            "documents": int(len(doc_ids)),
            "tokens": int(total_tokens),
            "sha256": sha256_file(out_bin),
            "doc_indices_sha256": sha256_doc_indices(doc_ids),
        }
        if sources is not None:
            sub_src = sources[doc_ids]
            w_cnt = int((sub_src == 0).sum())
            f_cnt = int((sub_src == 1).sum())
            entry["wiki_docs"] = w_cnt
            entry["fineweb_docs"] = f_cnt
            entry["wiki_ratio"] = round(w_cnt / max(1, len(doc_ids)), 6)
        subsets_info[f"train_{tag}"] = entry
        print(
            f"[+] Created subset train_{tag}.bin: {len(doc_ids):,} docs, "
            f"{total_tokens:,} tokens ({out_bin.stat().st_size / 1024**2:.1f} MB)"
        )

    manifest: dict[str, object] = {
        "source_train": str(train_bin).replace("\\", "/"),
        "source_train_sha256": sha256_file(train_bin),
        "source_offsets": str(offsets_path).replace("\\", "/"),
        "source_documents": int(num_docs),
        "source_tokens": int(len(source_tokens)),
        "seed": int(seed),
        "nested": True,
        "stratified": stratified,
        "subsets": subsets_info,
    }
    if sources is not None:
        manifest["source_wiki_docs"] = int((sources == 0).sum())
        manifest["source_fineweb_docs"] = int((sources == 1).sum())
        manifest["source_wiki_ratio"] = round(float((sources == 0).mean()), 6)

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[+] Wrote subset manifest (stratified={stratified}): {manifest_path}")
    return manifest_path


def _parse_csv_or_list(values: Iterable[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for item in values:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def resolve_stages(raw_stages: Iterable[str] | None) -> list[str]:
    items = _parse_csv_or_list(raw_stages)
    expanded: list[str] = []
    for item in items:
        if item in STAGE_ALIASES:
            expanded.extend(STAGE_ALIASES[item])
        else:
            expanded.append(item)
    if not expanded or "all" in expanded:
        return list(ALL_STAGES)
    unknown = [s for s in expanded if s not in ALL_STAGES]
    if unknown:
        valid = list(ALL_STAGES) + sorted(STAGE_ALIASES.keys())
        raise ValueError(f"Stage không hợp lệ: {unknown}. Hợp lệ: {valid}")
    return [s for s in ALL_STAGES if s in set(expanded)]


def _corpus_ready(data_dir: Path) -> bool:
    required = (
        "train.bin",
        "val.bin",
        "test.bin",
        "test_wiki.bin",
        "train_offsets.npy",
        "tokenizer.json",
    )
    return all((data_dir / f).exists() for f in required)


def _subsets_ready(data_dir: Path) -> bool:
    subsets_dir = data_dir / "subsets"
    required = (
        "manifest.json",
        "train_10.bin",
        "train_10_offsets.npy",
        "train_30.bin",
        "train_30_offsets.npy",
    )
    return all((subsets_dir / f).exists() for f in required)


def build_train_command(
    config_path: Path,
    run_dir: Path,
    nproc: int,
    resume: bool = False,
    max_hours: float | None = None,
) -> list[str]:
    if nproc > 1:
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={nproc}",
            "train_ddp.py",
        ]
    else:
        cmd = [sys.executable, "train_ddp.py"]
    cmd.extend(["--config", str(config_path), "--run-dir", str(run_dir)])
    if resume:
        cmd.append("--resume")
    if max_hours is not None:
        cmd.extend(["--max-hours", str(max_hours)])
    return cmd


def _build_eval_command(
    exp: SuiteExperiment,
    args: argparse.Namespace,
    split: str,
    suffix: str,
) -> tuple[list[str], Path, Path]:
    ckpt = args.runs_dir / exp.name / "best.pt"
    out_json = args.results_dir / f"{exp.name}_{suffix}.json"
    cmd = [
        sys.executable,
        "evaluate.py",
        "--checkpoint",
        str(ckpt),
        "--data-dir",
        str(args.data_dir),
        "--split",
        split,
        "--device",
        args.device,
        "--batch-size",
        str(args.eval_batch_size),
        "--out",
        str(out_json),
        "--name",
        f"{exp.name}_{suffix}",
    ]
    if exp.subset_rel_train is not None:
        cmd.extend(["--train-file", str(args.data_dir / exp.subset_rel_train)])
    return cmd, ckpt, out_json


def resolve_sft_base_checkpoint(args: argparse.Namespace) -> Path:
    if args.sft_base_checkpoint.exists():
        return args.sft_base_checkpoint
    fallback = args.runs_dir / "scale_27m" / "best.pt"
    if fallback.exists():
        return fallback
    return args.sft_base_checkpoint


def build_execution_plan(args: argparse.Namespace) -> list[dict]:
    """Lập kế hoạch các bước thực thi theo đúng thứ tự ưu tiên (hỗ trợ cả --dry-run và unit test)."""
    stages = resolve_stages(args.stages)
    only_set = set(_parse_csv_or_list(args.only))
    unknown_only = sorted(only_set - set(EXPERIMENT_BY_NAME))
    if unknown_only:
        raise ValueError(f"Tên experiment không hợp lệ trong --only: {unknown_only}")

    plan: list[dict] = []

    if "prepare" in stages:
        ready = _corpus_ready(args.data_dir) and not args.force_prepare
        cmd = [
            sys.executable,
            "scripts/data/prepare_corpus_multidomain.py",
            "--raw-dir",
            str(args.raw_dir),
            "--out-dir",
            str(args.data_dir),
        ]
        if args.tokenizer_path and args.tokenizer_path.exists():
            cmd.extend(["--tokenizer-path", str(args.tokenizer_path)])
        plan.append(
            {
                "stage": "prepare",
                "name": "prepare_corpus",
                "action": "skip" if ready else "run",
                "reason": "corpus exists" if ready else "download & tokenize multidomain corpus",
                "cmd": cmd,
            }
        )

    if "subsets" in stages:
        ready = _subsets_ready(args.data_dir) and not args.force_subsets
        plan.append(
            {
                "stage": "subsets",
                "name": "make_subsets",
                "action": "skip" if ready else "run",
                "reason": "subsets exist" if ready else "build nested 10% & 30% subsets + offsets",
                "cmd": None,
            }
        )

    if "bigram" in stages:
        bigram_wiki = args.results_dir / "bigram_test_wiki.json"
        bigram_mixed = args.results_dir / "bigram_test_mixed.json"
        bigram_done = bigram_wiki.exists() and bigram_mixed.exists() and not args.force_eval
        cmd = [
            sys.executable,
            "scripts/scaling/run_bigram_multidomain.py",
            "--data-dir",
            str(args.data_dir),
            "--results-dir",
            str(args.results_dir),
            "--block-size",
            "512",
        ]
        if args.force_eval:
            cmd.append("--force")
        plan.append(
            {
                "stage": "bigram",
                "name": "bigram_addk",
                "action": "skip" if bigram_done else "run",
                "reason": "bigram json exists" if bigram_done else "run vectorized CPU Bigram Add-k",
                "cmd": cmd,
            }
        )

    for train_stage in GPU_STAGES:
        if train_stage not in stages:
            continue
        for exp in SUITE_EXPERIMENTS:
            if exp.stage != train_stage:
                continue
            if only_set and exp.name not in only_set:
                continue
            cfg_path = args.configs_dir / exp.config_filename
            cfg = load_yaml(cfg_path)
            target_steps = int(cfg["training"]["max_steps"])
            run_dir = args.runs_dir / exp.name
            action = determine_run_action(run_dir, target_steps)
            cmd = build_train_command(
                cfg_path,
                run_dir,
                nproc=args.nproc,
                resume=(action == "resume"),
                max_hours=args.max_hours,
            )
            plan.append(
                {
                    "stage": train_stage,
                    "name": exp.name,
                    "action": action,
                    "target_steps": target_steps,
                    "config": str(cfg_path),
                    "run_dir": str(run_dir),
                    "cmd": cmd,
                }
            )

    # SFT 0% replay nằm đúng vị trí ưu tiên 5 (sau ablation_core, trước ablation_xl)
    if "sft_ablation" in stages:
        sft_out_dir = args.runs_dir / "ablation_sft_no_replay"
        sft_metrics = sft_out_dir / "sft_test_metrics_wiki.json"
        sft_done = sft_metrics.exists() and not args.force_sft
        base_ckpt = resolve_sft_base_checkpoint(args)
        cmd = [
            sys.executable,
            "sft_train.py",
            "--checkpoint",
            str(base_ckpt),
            "--data-dir",
            str(args.data_dir),
            "--out-dir",
            str(sft_out_dir),
            "--out-name",
            "best_deep_27m_sft_no_replay.pt",
            "--replay-ratio",
            "0.0",
            "--eval-wiki-split",
            "test_wiki",
            "--device",
            args.device,
            "--seed",
            str(args.seed),
        ]
        if args.sft_qa_file and args.sft_qa_file.exists():
            cmd.extend(["--qa-file", str(args.sft_qa_file)])
        sft_step = {
            "stage": "sft_ablation",
            "name": "sft_no_replay",
            "action": "skip" if sft_done else "run",
            "reason": "sft_no_replay exists" if sft_done else "train SFT 0% replay from 30k Deep-27M",
            "out_dir": str(sft_out_dir),
            "base_checkpoint": str(base_ckpt),
            "cmd": cmd,
        }
        # Chèn trước ablation_xl nếu ablation_xl đã được đưa vào plan
        insert_idx = next(
            (i for i, p in enumerate(plan) if p["stage"] == "ablation_xl"),
            len(plan),
        )
        plan.insert(insert_idx, sft_step)

    if "eval" in stages:
        for exp in SUITE_EXPERIMENTS:
            if only_set and exp.name not in only_set:
                continue
            for split, suffix in (("test_wiki", "test_wiki"), ("test", "test_mixed")):
                cmd, ckpt, out_json = _build_eval_command(exp, args, split, suffix)
                if out_json.exists() and not args.force_eval:
                    action = "skip"
                    reason = "result json exists"
                elif not ckpt.exists():
                    action = "run_if_ckpt_exists"
                    reason = f"chờ checkpoint {ckpt}"
                else:
                    action = "run"
                    reason = f"evaluate {exp.name} on {split}"
                plan.append(
                    {
                        "stage": "eval",
                        "name": f"{exp.name}_{suffix}",
                        "action": action,
                        "reason": reason,
                        "checkpoint": str(ckpt),
                        "out": str(out_json),
                        "cmd": cmd,
                    }
                )

    if "analyze" in stages:
        cmd = [
            sys.executable,
            "scripts/scaling/analyze_deep_27m_suite.py",
            "--runs-dir",
            str(args.runs_dir),
            "--results-dir",
            str(args.results_dir),
            "--figs-dir",
            str(args.figs_dir),
            "--data-dir",
            str(args.data_dir),
            "--baseline-run-dir",
            str(args.baseline_run_dir),
        ]
        plan.append(
            {
                "stage": "analyze",
                "name": "analyze_suite",
                "action": "run",
                "reason": "aggregate metrics, fit power laws, write tables & figures",
                "cmd": cmd,
            }
        )

    return plan


def _run_subprocess(cmd: list[str], cwd: Path) -> None:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _eval_experiment_now(exp: SuiteExperiment, args: argparse.Namespace) -> None:
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for split, suffix in (("test_wiki", "test_wiki"), ("test", "test_mixed")):
        cmd, ckpt, out_json = _build_eval_command(exp, args, split, suffix)
        if not ckpt.exists():
            continue
        if out_json.exists() and not args.force_eval:
            continue
        _run_subprocess(cmd, REPO_ROOT)


def execute_plan(plan: list[dict], args: argparse.Namespace) -> None:
    for item in plan:
        stage = item["stage"]
        name = item["name"]
        action = item["action"]

        if action == "skip":
            print(f"[SKIP] [{stage}] {name}: {item.get('reason', 'already complete')}")
            if args.eval_after_each and stage in GPU_STAGES:
                _eval_experiment_now(EXPERIMENT_BY_NAME[name], args)
            continue

        if args.dry_run:
            cmd_str = " ".join(item["cmd"]) if item["cmd"] else "<internal Python step>"
            print(f"[DRY-RUN] [{stage}] {name} ({action}): {cmd_str}")
            continue

        if stage == "subsets":
            build_multidomain_subsets(
                args.data_dir,
                fractions=(0.1, 0.3),
                seed=args.seed,
                force=args.force_subsets,
            )
            continue

        if stage == "sft_ablation":
            base_ckpt = resolve_sft_base_checkpoint(args)
            if not base_ckpt.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy checkpoint gốc cho SFT ablation tại {base_ckpt}. "
                    "Hãy truyền --sft-base-checkpoint hoặc chạy anchor (scale_27m) trước."
                )
            cmd = list(item["cmd"])
            ckpt_idx = cmd.index("--checkpoint") + 1
            cmd[ckpt_idx] = str(base_ckpt)
            _run_subprocess(cmd, REPO_ROOT)
            continue

        if stage == "eval":
            ckpt = Path(item["checkpoint"])
            out_json = Path(item["out"])
            if not ckpt.exists():
                print(f"[WARN] [eval] Bỏ qua {name} vì chưa có checkpoint {ckpt}")
                continue
            if out_json.exists() and not args.force_eval:
                print(f"[SKIP] [eval] {name}: result json exists")
                continue
            args.results_dir.mkdir(parents=True, exist_ok=True)
            _run_subprocess(item["cmd"], REPO_ROOT)
            continue

        _run_subprocess(item["cmd"], REPO_ROOT)
        if args.eval_after_each and stage in GPU_STAGES:
            _eval_experiment_now(EXPERIMENT_BY_NAME[name], args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Orchestrator cho bộ thí nghiệm thống nhất GPT-Deep-27M (11 GPU runs + Bigram + SFT 0% Replay)"
    )
    ap.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        help=f"Các stage cần chạy (mặc định: all). Hỗ trợ: {', '.join(ALL_STAGES)}, ablation",
    )
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Chỉ chạy các experiment cụ thể (ví dụ: baseline_lstm scale_xs scale_27m)",
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed_multidomain"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument(
        "--tokenizer-path",
        type=Path,
        default=Path("runs/gpt_deep_27m/tokenizer.json"),
        help="Tokenizer có sẵn để tái sử dụng khi prepare corpus (nếu tồn tại)",
    )
    ap.add_argument("--configs-dir", type=Path, default=Path("configs/deep_27m_suite"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/deep_27m_suite"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/deep_27m_suite"))
    ap.add_argument("--figs-dir", type=Path, default=Path("figs"))
    ap.add_argument("--baseline-run-dir", type=Path, default=Path("runs/gpt_deep_27m"))
    ap.add_argument(
        "--sft-base-checkpoint",
        type=Path,
        default=Path("runs/gpt_deep_27m/best_deep_27m.pt"),
    )
    ap.add_argument(
        "--sft-qa-file",
        type=Path,
        default=Path("data/sft_qa_8000.jsonl"),
        help="File JSONL 8.000 mẫu QA cố định dùng cho SFT ablation (nếu tồn tại)",
    )
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-after-each", action="store_true", help="Eval ngay test_wiki & test sau mỗi GPU run")
    ap.add_argument("--force-prepare", action="store_true")
    ap.add_argument("--force-subsets", action="store_true")
    ap.add_argument("--force-sft", action="store_true")
    ap.add_argument("--force-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    plan = build_execution_plan(args)
    execute_plan(plan, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
