import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
import zlib

import torch
from tokenizers import Tokenizer

from evaluate import load_checkpoint, resolve_device
from generate import generate


SETTINGS: dict[str, dict] = {
    "greedy": {"greedy": True, "temperature": 1.0, "top_k": None, "top_p": None},
    "t0.5": {"greedy": False, "temperature": 0.5, "top_k": None, "top_p": None},
    "t0.8": {"greedy": False, "temperature": 0.8, "top_k": None, "top_p": None},
    "t1.0": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": None},
    "t1.2": {"greedy": False, "temperature": 1.2, "top_k": None, "top_p": None},
    "topk10": {"greedy": False, "temperature": 1.0, "top_k": 10, "top_p": None},
    "topk50": {"greedy": False, "temperature": 1.0, "top_k": 50, "top_p": None},
    "topp0.9": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": 0.9},
    "topp0.95": {"greedy": False, "temperature": 1.0, "top_k": None, "top_p": 0.95},
}


@dataclass(frozen=True)
class SamplingJob:
    setting: str
    prompt_id: int
    sample_idx: int
    seed: int


def job_seed(setting: str, prompt_id: int, sample_idx: int) -> int:
    """Deterministic 32-bit seed derived from (setting, prompt_id, sample_idx)."""
    key = f"{setting}:{prompt_id}:{sample_idx}".encode("utf-8")
    return zlib.crc32(key) & 0xFFFFFFFF


def build_jobs(
    prompts: list[dict],
    settings: Iterable[str] | dict[str, dict] = SETTINGS,
    samples_per_prompt: int = 5,
) -> list[SamplingJob]:
    """Build deterministic list of sampling jobs across prompts and settings."""
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")

    setting_names = list(settings.keys()) if isinstance(settings, dict) else list(settings)
    jobs: list[SamplingJob] = []
    for setting_name in setting_names:
        if setting_name not in SETTINGS:
            raise ValueError(f"Setting '{setting_name}' không nằm trong SETTINGS")
        is_greedy = bool(SETTINGS[setting_name]["greedy"])
        n_samples = 1 if is_greedy else samples_per_prompt
        for prompt in prompts:
            prompt_id = int(prompt["id"])
            for sample_idx in range(n_samples):
                jobs.append(
                    SamplingJob(
                        setting=setting_name,
                        prompt_id=prompt_id,
                        sample_idx=sample_idx,
                        seed=job_seed(setting_name, prompt_id, sample_idx),
                    )
                )
    return jobs


def load_existing_keys(out_path: Path) -> set[tuple[str, str, int, int]]:
    """Read already-completed (model, setting, prompt_id, sample_idx) keys from JSONL."""
    seen: set[tuple[str, str, int, int]] = set()
    if not out_path.exists():
        return seen
    with open(out_path, "r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            seen.add(
                (
                    str(rec["model"]),
                    str(rec["setting"]),
                    int(rec["prompt_id"]),
                    int(rec["sample_idx"]),
                )
            )
    return seen


def run_grid(
    model,
    tokenizer,
    prompts: list[dict],
    model_name: str,
    out_path: str | Path,
    block_size: int,
    max_new_tokens: int = 128,
    setting_names: Iterable[str] | None = None,
    samples_per_prompt: int = 5,
    prepend_eos: bool = False,
    device: str | torch.device = "cpu",
    show_progress: bool = True,
) -> dict[str, int | float]:
    """Execute sampling grid and append each generated sample immediately to JSONL with resume."""
    selected = list(SETTINGS.keys()) if setting_names is None else list(setting_names)
    jobs = build_jobs(prompts, selected, samples_per_prompt=samples_per_prompt)
    prompt_map = {int(p["id"]): str(p["text"]) for p in prompts}
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_keys(out_file)

    pending_jobs = [
        job
        for job in jobs
        if (model_name, job.setting, job.prompt_id, job.sample_idx) not in existing
    ]
    skipped = len(jobs) - len(pending_jobs)
    if show_progress:
        print(
            f"[{model_name}] Tổng job={len(jobs)}, đã có={skipped}, cần chạy={len(pending_jobs)}",
            flush=True,
        )

    t0 = time.perf_counter()
    total_pending = len(pending_jobs)
    with open(out_file, "a", encoding="utf-8") as stream:
        for idx, job in enumerate(pending_jobs, start=1):
            prompt_ids = list(tokenizer.encode(prompt_map[job.prompt_id]).ids)
            if prepend_eos and eos_id is not None:
                prompt_ids = [eos_id] + prompt_ids

            cfg = SETTINGS[job.setting]
            new_ids = generate(
                model=model,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                block_size=block_size,
                temperature=cfg["temperature"],
                top_k=cfg["top_k"],
                top_p=cfg["top_p"],
                greedy=cfg["greedy"],
                eos_id=eos_id,
                seed=job.seed,
                device=device,
            )
            decoded = tokenizer.decode(prompt_ids + new_ids, skip_special_tokens=True)
            record = {
                "model": model_name,
                "setting": job.setting,
                "prompt_id": job.prompt_id,
                "sample_idx": job.sample_idx,
                "text": decoded,
                "prepend_eos": bool(prepend_eos),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

            if show_progress and (idx == 1 or idx == total_pending or idx % 10 == 0):
                elapsed = time.perf_counter() - t0
                avg_sec = elapsed / idx
                eta_sec = avg_sec * (total_pending - idx)
                print(
                    f"[{model_name}] {idx}/{total_pending} ({idx * 100 / total_pending:.1f}%) "
                    f"| {avg_sec:.2f}s/mẫu | ETA {eta_sec:.1f}s",
                    flush=True,
                )

    elapsed_total = time.perf_counter() - t0
    return {
        "total_jobs": len(jobs),
        "skipped": skipped,
        "generated": total_pending,
        "elapsed_seconds": elapsed_total,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy lưới sampling cho một checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Đường dẫn checkpoint (.pt)")
    parser.add_argument("--name", required=True, help="Tên mô hình ghi vào JSONL")
    parser.add_argument(
        "--tokenizer",
        default="data/processed/tokenizer.json",
        help="Đường dẫn tokenizer.json",
    )
    parser.add_argument(
        "--prompts",
        default="prompts/prompts_vi.json",
        help="Đường dẫn file prompts JSON",
    )
    parser.add_argument("--out", default="results/samples.jsonl", help="File JSONL đầu ra")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Số token sinh tối đa mỗi mẫu")
    parser.add_argument(
        "--settings",
        default=None,
        help="Danh sách tên chế độ phân cách bởi dấu phẩy (mặc định: tất cả 9 chế độ)",
    )
    parser.add_argument("--samples-per-prompt", type=int, default=5, help="Số mẫu mỗi prompt (trừ greedy)")
    parser.add_argument("--prepend-eos", action="store_true", help="Chèn token EOS vào đầu prompt")
    parser.add_argument("--device", default="auto", help="Thiết bị chạy: auto, cpu, cuda, ...")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    device_obj = resolve_device(args.device)
    model, ckpt_meta = load_checkpoint(args.checkpoint, device=device_obj)
    block_size = int(ckpt_meta["config"]["model"]["block_size"])

    tokenizer = Tokenizer.from_file(args.tokenizer)
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    setting_names = None
    if args.settings is not None:
        setting_names = [s.strip() for s in args.settings.split(",") if s.strip()]

    run_grid(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        model_name=args.name,
        out_path=args.out,
        block_size=block_size,
        max_new_tokens=args.max_new_tokens,
        setting_names=setting_names,
        samples_per_prompt=args.samples_per_prompt,
        prepend_eos=args.prepend_eos,
        device=device_obj,
        show_progress=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
