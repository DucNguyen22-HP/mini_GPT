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
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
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


def encode_qa(tok, eos_id, max_len, instruction, output):
    prompt = tok.encode(f"### Câu hỏi: {instruction}\n### Trả lời:").ids
    answer = tok.encode(" " + output).ids
    if not prompt or not answer or len(prompt) + len(answer) > max_len:
        return None
    return prompt + answer, [-100] * (len(prompt) - 1) + answer + [eos_id]


def load_frozen_qa(path: Path, tok, expected_sha256: str, max_len: int = 512):
    from scripts.evaluation.final_evidence import verify_file

    verify_file(path, expected_sha256, "QA")
    groups = {"train": [], "val": []}
    seen = set()
    vocab = tok.get_vocab_size()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("split") not in groups:
            raise ValueError("QA JSONL requires the original train or val split")
        if "x" in row and "y" in row:
            x, y = row["x"], row["y"]
            mask = 0
            while mask < len(y) and y[mask] == -100:
                mask += 1
            if not (1 <= len(x) == len(y) <= max_len and mask < len(y) and y[-1] == 0
                    and all(isinstance(i, int) and 0 < i < vocab for i in x)
                    and y[mask:-1] == x[mask + 1:]):
                raise ValueError("Frozen QA sequence or answer mask differs")
        else:
            instruction, output = row["instruction"], row["output"]
            if not isinstance(instruction, str) or not isinstance(output, str) or not instruction.strip() or not output.strip():
                raise ValueError("Empty frozen QA instruction or answer")
            encoded = encode_qa(tok, 0, max_len, instruction, output)
            if encoded is None:
                raise ValueError("Frozen QA text does not fit the original context")
            x, y = encoded
        mask = len(y) - len([i for i in y if i != -100])
        prompt_key = tuple(x[:mask + 1])
        if prompt_key in seen:
            raise ValueError("Duplicate frozen QA prompt")
        seen.add(prompt_key)
        groups[row["split"]].append((x, y))
    if (len(groups["train"]), len(groups["val"])) != (7700, 300):
        raise ValueError("Expected original frozen QA counts of 7700 train and 300 val")
    return groups["train"], groups["val"]


def check_replay(ratio: float, train_bin: Path) -> None:
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("Replay ratio must be non-negative")
    if ratio > 0 and not train_bin.is_file():
        raise FileNotFoundError(train_bin)


def paired_epoch(qa, replay, seed, epoch):
    """Use identical QA permutations across arms, then insert shuffled replay windows."""
    questions = list(qa)
    random.Random(seed + epoch).shuffle(questions)
    if not replay:
        return questions
    rng = random.Random(f"{seed}:replay:{epoch}")
    windows = list(replay)
    rng.shuffle(windows)
    size = len(qa) + len(replay)
    slots = set(rng.sample(range(size), len(replay)))
    qa_iter, window_iter = iter(questions), iter(windows)
    return [next(window_iter) if i in slots else next(qa_iter) for i in range(size)]


def collate_qa(rows, pad_id):
    length = max(len(x) for x, _ in rows)
    inputs = [x + [pad_id] * (length - len(x)) for x, _ in rows]
    targets = [y + [-100] * (length - len(y)) for _, y in rows]
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def evaluate_qa(model, rows, pad_id, batch_size, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(rows), batch_size):
        x, y = collate_qa(rows[start:start + batch_size], pad_id)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += F.cross_entropy(
            logits.flatten(0, 1).float(), y.flatten(), ignore_index=-100, reduction="sum"
        ).item()
        total_tokens += int((y != -100).sum().item())
    if not total_tokens:
        raise ValueError("QA validation needs scored answer tokens")
    nll = total_loss / total_tokens
    return nll, math.exp(nll)


def load_filtered_qa(tok: Tokenizer, eos_id: int, max_len: int, target_qa: int) -> list[tuple[list[int], list[int]]]:
    from datasets import load_dataset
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
                enc = encode_qa(tok, eos_id, max_len, inst, out)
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
    ap.add_argument("--qa-file", type=Path, help="Frozen JSONL with the original ordered train and val splits")
    ap.add_argument("--qa-sha256")
    ap.add_argument("--pretrain-metrics", type=Path, help="Wiki evaluation of the paired SFT starting checkpoint")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    if args.pretrain_metrics and not args.qa_file:
        ap.error("--pretrain-metrics requires --qa-file and --qa-sha256")
    if bool(args.qa_file) != bool(args.qa_sha256) or (args.verify_only and not args.qa_file):
        ap.error("--qa-file and --qa-sha256 must be supplied together for frozen QA")
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    if args.qa_file:
        from scripts.evaluation.final_evidence import DEEP, read_json, verify_file

        evidence = Path(__file__).resolve().parent / DEEP
        baseline = read_json(args.pretrain_metrics or evidence / "test_metrics_wiki.json")
        if baseline.get("split") != "test_wiki" or baseline.get("partial", False):
            raise ValueError("Expected a complete Wiki test evaluation")
        verify_file(args.checkpoint, baseline["checkpoint_sha256"], "pretrain checkpoint")
        verify_file(args.data_dir / "tokenizer.json", baseline["tokenizer_sha256"], "pretrain tokenizer")
        if not args.verify_only:
            if args.eval_wiki_split != "test_wiki":
                raise ValueError("Frozen QA requires the original Wiki test for evaluation")
            verify_file(args.data_dir / "test_wiki.bin", baseline["data_sha256"], "Wiki test")
            if args.out_dir.exists() and any(args.out_dir.iterdir()):
                raise FileExistsError(args.out_dir)

    if args.qa_file:
        torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device=device)
    tok = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|endoftext|>")
    pad_id = tok.token_to_id("<|pad|>")
    max_len = int(model.block_size)

    rng = random.Random(args.seed)
    if args.qa_file:
        if eos_id != 0 or args.seed != 42:
            raise ValueError("Frozen QA expects EOS 0 and the original seed 42")
        train_qa, val_qa = load_frozen_qa(args.qa_file, tok, args.qa_sha256, max_len)
        # Advance the RNG across the original pre-split shuffle without reordering either split.
        rng.shuffle(list(range(len(train_qa) + len(val_qa))))
        check_replay(args.replay_ratio, args.data_dir / "train.bin")
        if args.pretrain_metrics:
            if meta["step"] != baseline["checkpoint_step"] or meta["vocab_size"] != tok.get_vocab_size():
                raise ValueError("Pretrain checkpoint metadata differs from evaluation")
            for key, name in (("train", "train.bin"), ("validation", "val.bin"), ("tokenizer", "tokenizer.json")):
                verify_file(args.data_dir / name, meta["fingerprints"][key], key)
    else:
        qa_pairs = load_filtered_qa(tok, eos_id=eos_id, max_len=max_len, target_qa=args.target_qa)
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

    sft_ckpt = args.out_dir / args.out_name
    sft_log = []
    recipe = ({"qa_sha256": args.qa_sha256, "seed": args.seed,
               "replay_ratio": args.replay_ratio, "initial_checkpoint_sha256": meta["sha256"],
               "epochs": args.epochs, "batch_size": args.batch_size, "accum_steps": args.accum_steps,
               "peak_lr": args.peak_lr, "min_lr": args.min_lr} if args.qa_file else None)
    nll0, ppl0 = evaluate_qa(model, val_qa, pad_id, args.batch_size, device)
    sft_log.append({"epoch": 0, "val_nll": nll0, "val_ppl": ppl0})
    print(f"[SFT Epoch 0] val_nll={nll0:.4f}, val_ppl={ppl0:.2f}", flush=True)

    if args.qa_file and not args.pretrain_metrics:
        initial = json.loads((evidence / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
        if abs(ppl0 - initial["val_ppl"]) > 0.01 or not math.isfinite(ppl0):
            raise ValueError(f"Frozen QA epoch-0 PPL {ppl0:.6f} does not match {initial['val_ppl']:.6f}")
    if not math.isfinite(ppl0):
        raise ValueError("Invalid QA evaluation at epoch zero")
    if args.verify_only:
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if recipe is not None:
        recipe.update(qa_train=len(train_qa), qa_validation=len(val_qa), replay_windows=len(replay_pairs),
                      paired_order=bool(args.pretrain_metrics), updates=total_opt_steps,
                      warmup_steps=warmup_sft, replay_length=min(max_len, 384))
        (args.out_dir / "frozen_qa_recipe.json").write_text(
            json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    best_nll, opt_step = float("inf"), 0
    started = time.monotonic()
    for ep in range(1, args.epochs + 1):
        model.train()
        if args.pretrain_metrics:
            train_mix = paired_epoch(train_qa, replay_pairs, args.seed, ep)
        else:
            rng.shuffle(train_mix)
        opt.zero_grad(set_to_none=True)
        for idx, i in enumerate(range(0, len(train_mix), args.batch_size), 1):
            x, y = collate_qa(train_mix[i : i + args.batch_size], pad_id)
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                group_start = ((idx - 1) // args.accum_steps) * args.accum_steps * args.batch_size
                microsteps = min(args.accum_steps, math.ceil((len(train_mix) - group_start) / args.batch_size))
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
                loss = loss / (microsteps if args.pretrain_metrics else args.accum_steps)
            scaler.scale(loss).backward()
            if idx % args.accum_steps == 0 or i + args.batch_size >= len(train_mix):
                opt_step += 1
                cur_lr = sft_lr(opt_step)
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if args.pretrain_metrics and scaler.get_scale() < old_scale:
                    raise FloatingPointError(f"FP16 overflow at update {opt_step}")
                opt.zero_grad(set_to_none=True)
                if args.qa_file and (opt_step % 50 == 0 or opt_step == total_opt_steps):
                    elapsed = time.monotonic() - started
                    eta = elapsed * (total_opt_steps - opt_step) / opt_step
                    print(f"[SFT] step {opt_step}/{total_opt_steps}, epoch {ep}/{args.epochs}; "
                          f"estimated remaining {eta / 60:.1f} min", flush=True)

        nll, ppl = evaluate_qa(model, val_qa, pad_id, args.batch_size, device)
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
                    "sft_recipe": recipe,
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
                "-X", "utf8", str(Path(__file__).with_name("evaluate.py")),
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
