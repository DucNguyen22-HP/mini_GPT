"""
Instruction-Tuning (SFT) có chống quên kiến thức nền bằng Pretrain Replay (18%)
và Warmup + Cosine LR Schedule cho Mini-GPT tiếng Việt.

Cách chạy:
  python sft_train.py \
      --checkpoint runs/gpt_deep_27m/best_deep_27m.pt \
      --data-dir data/processed_multidomain \
      --out-dir runs/gpt_deep_27m
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer
from torch.nn import functional as F

import train as train_mod
from evaluate import load_checkpoint, resolve_device

VI_CHAR_RE = re.compile(
    r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]",
    re.IGNORECASE,
)
BAD_KW = (
    "def ", "import ", "print(", "return ", "```", "<html>",
    "select ", "python", "javascript", "sql", "c++", "java ",
)
CANDIDATE_SFT = [
    ("bkai-foundation-models/vi-alpaca", "train"),
    ("vilm/vietnamese-alpaca", "train"),
    ("5CD-AI/Vietnamese-395k-open-hermes", "train"),
]


def load_filtered_qa(tok: Tokenizer, eos_id: int, max_len: int, target_qa: int) -> list[tuple[list[int], list[int]]]:
    def encode_qa(inst: str, out: str):
        p_ids = tok.encode(f"### Câu hỏi: {inst}\n### Trả lời:").ids
        a_ids = tok.encode(" " + out).ids
        full = p_ids + a_ids + [eos_id]
        if not p_ids or not a_ids or len(full) - 1 > max_len:
            return None
        return full[:-1], [-100] * (len(p_ids) - 1) + a_ids + [eos_id]

    qa_pairs, seen_q, list_cnt = [], set(), 0
    for repo_id, sp_name in CANDIDATE_SFT:
        if len(qa_pairs) >= target_qa:
            break
        try:
            print(f"[*] Tải dữ liệu SFT từ {repo_id}...", flush=True)
            ds = load_dataset(repo_id, split=sp_name, streaming=True)
            for item in ds:
                if "instruction" in item and "output" in item:
                    inst = unicodedata.normalize("NFC", (item.get("instruction") or "")).strip()
                    inp = unicodedata.normalize("NFC", (item.get("input") or "")).strip()
                    out = unicodedata.normalize("NFC", (item.get("output") or "")).strip()
                    if inp:
                        inst = f"{inst}\n{inp}"
                elif (
                    "conversations" in item
                    and isinstance(item["conversations"], list)
                    and len(item["conversations"]) >= 2
                ):
                    inst = unicodedata.normalize("NFC", (item["conversations"][0].get("value") or "")).strip()
                    out = unicodedata.normalize("NFC", (item["conversations"][1].get("value") or "")).strip()
                else:
                    continue
                if not inst or not out or len(out) < 15 or inst in seen_q:
                    continue
                if len(VI_CHAR_RE.findall(out)) < len(out) * 0.04:
                    continue
                low = (inst + " " + out).lower()
                if any(k in low for k in BAD_KW):
                    continue
                is_list = "\n1." in out or out.startswith("1.")
                if is_list and list_cnt >= int(target_qa * 0.15):
                    continue
                enc = encode_qa(inst, out)
                if enc is None:
                    continue
                seen_q.add(inst)
                if is_list:
                    list_cnt += 1
                qa_pairs.append(enc)
                if len(qa_pairs) >= target_qa:
                    break
        except Exception as exc:
            print(f"[CẢNH BÁO] Bỏ qua {repo_id} do lỗi: {exc}", flush=True)

    if len(qa_pairs) < 500:
        raise RuntimeError(f"Không đủ mẫu SFT hợp lệ (chỉ lấy được {len(qa_pairs)} mẫu).")
    return qa_pairs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SFT có chống quên kiến thức bằng Pretrain Replay")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint pretrain (.pt)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed_multidomain"), help="Thư mục chứa tokenizer.json và train.bin")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/gpt_deep_27m"), help="Thư mục lưu checkpoint SFT và log")
    ap.add_argument("--out-name", default="best_deep_27m_sft.pt", help="Tên file checkpoint SFT đầu ra")
    ap.add_argument("--target-qa", type=int, default=8000)
    ap.add_argument("--val-size", type=int, default=300)
    ap.add_argument("--replay-ratio", type=float, default=0.18)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum-steps", type=int, default=2)
    ap.add_argument("--peak-lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=3e-6)
    ap.add_argument("--eval-wiki-split", default="test_wiki", help="Split Wikipedia kiểm tra chống quên (để rỗng để bỏ qua)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    device = resolve_device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device=device)
    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    pad_id = tok.token_to_id("<|pad|>")
    max_len = int(model.block_size)

    qa_pairs = load_filtered_qa(tok, eos_id=eos_id, max_len=max_len, target_qa=args.target_qa)
    rng = random.Random(args.seed)
    rng.shuffle(qa_pairs)
    val_qa, train_qa = qa_pairs[: args.val_size], qa_pairs[args.val_size :]

    replay_pairs = []
    train_bin = args.data_dir / "train.bin"
    if args.replay_ratio > 0 and train_bin.exists():
        pre_arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
        seg_len = min(384, max_len)
        n_replay = int(len(train_qa) * args.replay_ratio)
        for _ in range(n_replay):
            st = rng.randint(0, len(pre_arr) - seg_len - 1)
            seg = [int(t) for t in pre_arr[st : st + seg_len + 1]]
            replay_pairs.append((seg[:-1], seg[1:]))

    train_mix = train_qa + replay_pairs
    print(f"[*] SFT data: {len(train_qa)} QA + {len(replay_pairs)} Replay | {len(val_qa)} val QA", flush=True)

    def collate(rows):
        m_len = max(len(x) for x, _ in rows)
        xs = [x + [pad_id] * (m_len - len(x)) for x, _ in rows]
        ys = [y + [-100] * (m_len - len(y)) for _, y in rows]
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    @torch.no_grad()
    def eval_sft(rows):
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        for i in range(0, len(rows), args.batch_size):
            x, y = collate(rows[i : i + args.batch_size])
            x, y = x.to(device), y.to(device)
            logits = model(x)
            tot_loss += F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), y.view(-1), ignore_index=-100, reduction="sum"
            ).item()
            tot_tok += int((y != -100).sum().item())
        nll = tot_loss / max(1, tot_tok)
        return nll, math.exp(nll)

    total_opt_steps = args.epochs * math.ceil(len(train_mix) / (args.batch_size * args.accum_steps))
    warmup_sft = max(20, int(total_opt_steps * 0.1))

    def sft_lr(st: int) -> float:
        if st <= warmup_sft:
            return args.peak_lr * st / warmup_sft
        p = (st - warmup_sft) / max(1, total_opt_steps - warmup_sft)
        return args.min_lr + (args.peak_lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.peak_lr,
        betas=(0.9, 0.95),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_ckpt = args.out_dir / args.out_name
    sft_log = []
    nll0, ppl0 = eval_sft(val_qa)
    sft_log.append({"epoch": 0, "val_nll": nll0, "val_ppl": ppl0})
    print(f"[SFT Epoch 0] val_nll={nll0:.4f}, val_ppl={ppl0:.2f}", flush=True)

    best_nll, opt_step = float("inf"), 0
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_mix)
        opt.zero_grad(set_to_none=True)
        for idx, i in enumerate(range(0, len(train_mix), args.batch_size), 1):
            x, y = collate(train_mix[i : i + args.batch_size])
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = (
                    F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                    / args.accum_steps
                )
            scaler.scale(loss).backward()
            if idx % args.accum_steps == 0 or i + args.batch_size >= len(train_mix):
                opt_step += 1
                cur_lr = sft_lr(opt_step)
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

        nll, ppl = eval_sft(val_qa)
        sft_log.append({"epoch": ep, "val_nll": nll, "val_ppl": ppl})
        print(f"[SFT Epoch {ep}] val_nll={nll:.4f}, val_ppl={ppl:.2f}", flush=True)
        if math.isfinite(nll) and nll < best_nll:
            best_nll = nll
            train_mod.save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "config": meta["config"],
                    "fingerprints": meta.get("fingerprints"),
                    "vocab_size": meta["vocab_size"],
                    "step": meta["step"] + opt_step,
                    "epoch": ep,
                    "val_nll": nll,
                },
                sft_ckpt,
            )

    (args.out_dir / "sft_metrics.jsonl").write_text(
        "\n".join(json.dumps(x) for x in sft_log), encoding="utf-8"
    )

    if args.eval_wiki_split and (args.data_dir / f"{args.eval_wiki_split}.bin").exists():
        out_metrics = args.out_dir / "sft_test_metrics_wiki.json"
        subprocess.run(
            [
                sys.executable,
                "evaluate.py",
                "--checkpoint", str(sft_ckpt),
                "--data-dir", str(args.data_dir),
                "--split", args.eval_wiki_split,
                "--name", f"{sft_ckpt.stem}_{args.eval_wiki_split}",
                "--batch-size", "16",
                "--out", str(out_metrics),
                "--device", str(device),
            ],
            check=True,
        )
        m = json.loads(out_metrics.read_text(encoding="utf-8"))
        print(f"[+] SFT trên {args.eval_wiki_split}: PPL={m['perplexity']:.2f} | BPB={m['bits_per_byte']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
