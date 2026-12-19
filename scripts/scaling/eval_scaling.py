import argparse
import json
from pathlib import Path
import time

import torch

from evaluate import (
    build_result_payload,
    describe_device,
    evaluate_model,
    load_checkpoint,
    load_split,
    resolve_device,
    verify_checkpoint_fingerprints,
    verify_tokenizer_sha256,
)


def _read_manifest_vocab_size(data_dir: Path) -> int | None:
    manifest_path = data_dir / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    vocab_size = manifest.get("vocab_size")
    return int(vocab_size) if vocab_size is not None else None


def evaluate_scaling_runs(
    runs_dir: str | Path = "runs/scaling",
    data_dir: str | Path = "data/processed",
    out_dir: str | Path = "results/scaling",
    split: str = "test",
    device: str = "auto",
    batch_size: int = 32,
    force: bool = False,
    allow_missing_fingerprint: bool = False,
) -> dict[str, str]:
    """Evaluate all scaling run subdirectories containing best.pt using evaluate.py protocol."""
    runs_root = Path(runs_dir)
    data_root = Path(data_dir)
    out_root = Path(out_dir)

    if not runs_root.exists():
        print(f"Chưa có thư mục runs: {runs_root} (chưa có checkpoint)")
        return {}

    subdirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    if not subdirs:
        print(f"Chưa có thư mục con nào trong {runs_root} (chưa có checkpoint)")
        return {}

    statuses: dict[str, str] = {}
    device_obj: torch.device | None = None
    device_name: str | None = None
    manifest_vocab_size: int | None = None
    tokenizer_sha256: str | None = None
    tokens = None
    data_info: dict | None = None
    any_checkpoint_found = False

    for run_dir in subdirs:
        name = run_dir.name
        ckpt_path = run_dir / "best.pt"
        out_path = out_root / f"{name}.json"

        if not ckpt_path.exists():
            print(f"[SKIP] {name}: chưa có checkpoint ({ckpt_path})")
            statuses[name] = "missing_checkpoint"
            continue

        any_checkpoint_found = True

        if out_path.exists() and not force:
            print(f"[SKIP] {name}: đã có kết quả tại {out_path} (dùng --force để ghi đè)")
            statuses[name] = "skipped_existing"
            continue

        if device_obj is None:
            device_obj = resolve_device(device)
            device_name = describe_device(device_obj)

        model, ckpt_meta = load_checkpoint(ckpt_path, device=device_obj)
        block_size = int(ckpt_meta["config"]["model"]["block_size"])

        if tokenizer_sha256 is None:
            manifest_vocab_size = _read_manifest_vocab_size(data_root)
            tokenizer_sha256 = verify_tokenizer_sha256(data_root)

        verify_checkpoint_fingerprints(
            ckpt_meta,
            tokenizer_sha256=tokenizer_sha256,
            vocab_size=manifest_vocab_size,
            allow_missing=allow_missing_fingerprint,
        )

        if tokens is None or data_info is None:
            tokens, data_info = load_split(data_root, split, vocab_size=ckpt_meta["vocab_size"])
        elif len(tokens) > 0 and int(tokens.max()) >= int(ckpt_meta["vocab_size"]):
            raise ValueError(
                f"Token ID trong split '{split}' vượt vocab_size của checkpoint '{name}': "
                f"max_id={int(tokens.max())}, vocab_size={ckpt_meta['vocab_size']}"
            )

        t0 = time.perf_counter()
        total_nll_nats, target_tokens = evaluate_model(
            model=model,
            tokens=tokens,
            block_size=block_size,
            device=device_obj,
            batch_size=batch_size,
            use_amp=False,
            show_progress=False,
        )
        eval_seconds = time.perf_counter() - t0

        payload = build_result_payload(
            name=name,
            split=split,
            data_info=data_info,
            ckpt_meta=ckpt_meta,
            tokenizer_sha256=tokenizer_sha256,
            context=block_size,
            device_name=device_name,
            target_tokens=target_tokens,
            total_nll_nats=total_nll_nats,
            eval_seconds=eval_seconds,
            partial=False,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[OK] {name}: step={payload['checkpoint_step']}, "
            f"ppl={payload['perplexity']:.4f}, bpb={payload['bits_per_byte']:.4f} -> {out_path}",
            flush=True,
        )
        statuses[name] = "evaluated"

        del model
        if device_obj.type == "cuda":
            torch.cuda.empty_cache()

    if not any_checkpoint_found:
        print(f"Chưa có checkpoint nào trong {runs_root}")

    return statuses


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá hàng loạt các checkpoint scaling theo giao thức evaluate.py")
    parser.add_argument("--runs-dir", default="runs/scaling", help="Thư mục chứa các run scaling (mặc định: runs/scaling)")
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Thư mục dữ liệu chứa manifest.json, tokenizer.json và <split>.bin",
    )
    parser.add_argument("--out-dir", default="results/scaling", help="Thư mục ghi kết quả JSON (mặc định: results/scaling)")
    parser.add_argument("--split", default="test", help="Tên split cần đánh giá (mặc định: test)")
    parser.add_argument("--device", default="auto", help="Thiết bị chạy: auto, cpu, cuda, ...")
    parser.add_argument("--batch-size", type=int, default=32, help="Kích thước batch (mặc định: 32)")
    parser.add_argument("--force", action="store_true", help="Ghi đè file JSON kết quả nếu đã tồn tại")
    parser.add_argument(
        "--allow-missing-fingerprint",
        action="store_true",
        help="Cho phép chạy tiếp nếu checkpoint không có fingerprints['tokenizer']",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate_scaling_runs(
        runs_dir=args.runs_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split=args.split,
        device=args.device,
        batch_size=args.batch_size,
        force=args.force,
        allow_missing_fingerprint=args.allow_missing_fingerprint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
