"""
Huấn luyện Mini-GPT hỗ trợ cả 1 GPU lẫn đa GPU (DistributedDataParallel - DDP),
tích hợp khởi tạo residual chuẩn GPT-2, respect_boundaries, tự động --resume
và giới hạn thời gian an toàn (--max-hours).

Cách chạy:
  - 1 GPU: python train_ddp.py --config configs/gpt_deep_27m.yaml --run-dir runs/gpt_deep_27m
  - 2 GPU: torchrun --nproc_per_node=2 --standalone train_ddp.py --config configs/gpt_deep_27m.yaml --run-dir runs/gpt_deep_27m
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from dataset import MemmapDataset
from models.factory import build_model


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_lr(step: int, settings: dict) -> float:
    warmup = settings["warmup_steps"]
    peak = settings["learning_rate"]
    floor = settings["min_learning_rate"]
    if step <= warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup - 1) / max(1, settings["max_steps"] - warmup - 1)
    return floor + (peak - floor) * (1.0 + math.cos(math.pi * min(1.0, progress))) / 2.0


def save_ckpt(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def eval_val(model, val_ds: MemmapDataset, batch_size: int, device: torch.device) -> tuple[float, int]:
    model.eval()
    data, block = val_ds.data, val_ds.block_size
    full, tail = divmod(len(data) - 1, block)
    tot_loss, tot_tok = 0.0, 0
    for st in range(0, full, batch_size):
        offs = np.arange(st, min(st + batch_size, full)) * block
        idx = offs[:, None] + np.arange(block + 1)
        b = torch.from_numpy(data[idx].astype(np.int64)).to(device, non_blocking=True)
        logits = model(b[:, :-1])
        tot_loss += F.cross_entropy(logits.flatten(0, 1).float(), b[:, 1:].reshape(-1), reduction="sum").item()
        tot_tok += b[:, 1:].numel()
    if tail:
        b = torch.from_numpy(data[full * block :].astype(np.int64)).unsqueeze(0).to(device)
        logits = model(b[:, :-1])
        tot_loss += F.cross_entropy(logits.flatten(0, 1).float(), b[:, 1:].reshape(-1), reduction="sum").item()
        tot_tok += b[:, 1:].numel()
    return tot_loss / tot_tok, tot_tok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Huấn luyện Mini-GPT (1 GPU hoặc đa GPU DDP)")
    ap.add_argument("--config", type=Path, required=True, help="File cấu hình YAML (vd: configs/gpt_deep_27m.yaml)")
    ap.add_argument("--run-dir", type=Path, required=True, help="Thư mục lưu checkpoint và metrics.jsonl")
    ap.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pt nếu có")
    ap.add_argument("--max-hours", type=float, default=8.0, help="Giới hạn thời gian chạy an toàn (giờ)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1

    if is_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_master = rank == 0

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s = cfg["training"]
    np.random.seed(s["seed"] + rank)
    torch.manual_seed(s["seed"] + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(s["seed"] + rank)

    fingerprints = {k: file_hash(p) for k, p in cfg["data"].items()}
    tok = Tokenizer.from_file(cfg["data"]["tokenizer"])
    vocab_size = tok.get_vocab_size()
    block = cfg["model"]["block_size"]

    train_ds = MemmapDataset(
        cfg["data"]["train"], block, respect_boundaries=bool(s.get("respect_boundaries", True))
    )
    val_ds = MemmapDataset(cfg["data"]["validation"], block) if is_master else None

    raw_model = build_model(cfg["model"], vocab_size).to(device)
    if hasattr(raw_model, "blocks"):
        res_std = 0.02 / math.sqrt(2.0 * cfg["model"]["n_layer"])
        for blk in raw_model.blocks:
            torch.nn.init.normal_(blk.attention.projection.weight, mean=0.0, std=res_std)
            torch.nn.init.normal_(blk.mlp[2].weight, mean=0.0, std=res_std)

    decay = [p for p in raw_model.parameters() if p.ndim >= 2]
    nodecay = [p for p in raw_model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": s["weight_decay"]}, {"params": nodecay, "weight_decay": 0.0}],
        lr=s["learning_rate"],
        betas=(0.9, 0.95),
    )
    use_amp = device.type == "cuda" and s["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_p = args.run_dir / "last.pt"
    best_p = args.run_dir / "best.pt"
    log_p = args.run_dir / "metrics.jsonl"
    step, best_loss = 0, math.inf

    if args.resume and last_p.exists():
        st = torch.load(last_p, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(st["model_state"])
        opt.load_state_dict(st["optimizer_state"])
        scaler.load_state_dict(st["scaler_state"])
        step, best_loss = int(st["step"]), float(st["best_loss"])
        if is_master:
            print(f"[*] RESUME từ step {step} (best_loss={best_loss:.4f})", flush=True)
    elif is_master:
        args.run_dir.mkdir(parents=True, exist_ok=True)
    if is_master:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "config.yaml").write_text(
            args.config.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if is_ddp:
        dist.barrier()

    model = DDP(raw_model, device_ids=[local_rank]) if (is_ddp and device.type == "cuda") else raw_model
    batch_size = int(s["batch_size"])
    total_accum = int(s["accumulation_steps"])
    if total_accum % world_size != 0:
        raise ValueError("accumulation_steps phải chia hết cho world_size")
    local_accum = total_accum // world_size
    toks_per_step = batch_size * total_accum * block

    if is_master:
        n_params = sum(p.numel() for p in raw_model.parameters())
        print(
            f"{args.config.stem}: {n_params:,} params | GPUs={world_size} | "
            f"tok/step={toks_per_step:,} | max_steps={s['max_steps']:,} | max_hours={args.max_hours}",
            flush=True,
        )

    t0 = time.time()
    t_log = t0
    log_steps = 0
    while step < s["max_steps"]:
        nxt = step + 1
        lr = get_lr(nxt, s)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=device)

        for micro in range(local_accum):
            sync_ctx = model.no_sync() if (is_ddp and micro < local_accum - 1) else nullcontext()
            x, y = train_ds.get_batch(batch_size, str(device))
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()) / local_accum
                scaler.scale(loss).backward()
            loss_acc += loss.detach()

        if is_ddp:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.SUM)
            loss_acc /= world_size
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < old_scale:
            if is_master:
                print(f"[FP16 overflow] step {nxt}, bỏ qua bước này", flush=True)
            continue

        step = nxt
        log_steps += 1

        stop_flag = torch.tensor([1 if ((time.time() - t0) / 3600.0 >= args.max_hours) else 0], device=device)
        if is_ddp:
            dist.broadcast(stop_flag, src=0)
        time_up = bool(stop_flag.item())

        do_val = (step % s["eval_every"] == 0) or (step == s["max_steps"]) or time_up
        do_log = (step % s["log_every"] == 0) or do_val

        if is_master and do_log:
            dt = max(1e-6, time.time() - t_log)
            tps = (log_steps * toks_per_step) / dt
            t_log = time.time()
            log_steps = 0
            row = {
                "step": step,
                "tokens_seen": step * toks_per_step,
                "lr": round(lr, 7),
                "train_loss": round(loss_acc.item(), 4),
                "grad_norm": round(float(gnorm.item()), 4),
                "tok_per_s": round(tps, 0),
                "elapsed_h": round((time.time() - t0) / 3600.0, 2),
            }
            if do_val:
                vl, vt = eval_val(raw_model, val_ds, batch_size=16, device=device)
                row["val_loss"] = round(vl, 4)
                row["val_ppl"] = round(math.exp(vl), 2)
                row["val_tokens"] = vt
                snap = {
                    "model_state": raw_model.state_dict(),
                    "config": cfg,
                    "fingerprints": fingerprints,
                    "vocab_size": vocab_size,
                    "step": step,
                    "val_loss": vl,
                }
                if vl < best_loss:
                    best_loss = vl
                    save_ckpt(snap, best_p)
                save_ckpt(
                    {
                        **snap,
                        "optimizer_state": opt.state_dict(),
                        "scaler_state": scaler.state_dict(),
                        "best_loss": best_loss,
                    },
                    last_p,
                )
            line = json.dumps(row)
            with log_p.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)

        if do_val and is_ddp:
            dist.barrier()
        if time_up:
            if is_master:
                print(f"[TIME GUARD] Đạt giới hạn {args.max_hours}h tại step {step}.", flush=True)
            break

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
