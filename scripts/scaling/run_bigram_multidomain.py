"""
Huấn luyện và đánh giá nhanh Baseline Bigram Add-k trên CPU bằng đếm ma trận vector hóa NumPy
cho corpus đa nguồn (~310M tokens), tương thích hoàn toàn với models.ngram.NGramLM(n=2, k=...).

Quét k in {0.1, 0.01, 0.001} trên val.bin (context reset mỗi block_size=512),
sau đó đánh giá trên test_wiki.bin và test.bin (mixed), xuất:
  - results/deep_27m_suite/bigram_test_wiki.json
  - results/deep_27m_suite/bigram_test_mixed.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_vocab_size(data_dir: Path, train_tokens: np.ndarray) -> int:
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("vocab_size"):
            return int(manifest["vocab_size"])
    tok_path = data_dir / "tokenizer.json"
    if tok_path.exists():
        from tokenizers import Tokenizer

        return int(Tokenizer.from_file(str(tok_path)).get_vocab_size())
    return int(train_tokens.max()) + 1 if len(train_tokens) > 0 else 16384


def _resolve_utf8_bytes(data_dir: Path, split: str, tokens: np.ndarray) -> int | None:
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        val = manifest.get("splits", {}).get(split, {}).get("utf8_bytes")
        if val is not None and int(val) > 0:
            return int(val)
    tok_path = data_dir / "tokenizer.json"
    if tok_path.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        eos_id = tok.token_to_id("<|endoftext|>")
        ids = [int(t) for t in tokens if eos_id is None or int(t) != eos_id]
        text = tok.decode(ids, skip_special_tokens=True)
        return len(text.encode("utf-8"))
    return None


def count_bigrams(
    train_tokens: np.ndarray,
    vocab_size: int,
    chunk_size: int = 5_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Đếm ma trận tần suất bigram (vocab_size, vocab_size) uint32 theo từng chunk tiết kiệm RAM."""
    counts = np.zeros((vocab_size, vocab_size), dtype=np.uint32)
    counts_flat = counts.reshape(-1)
    n = len(train_tokens)
    if n >= 2:
        v64 = np.int64(vocab_size)
        for st in range(0, n - 1, chunk_size):
            end = min(n - 1, st + chunk_size)
            ctx = np.asarray(train_tokens[st:end], dtype=np.int64)
            tgt = np.asarray(train_tokens[st + 1 : end + 1], dtype=np.int64)
            flat = ctx * v64 + tgt
            uniq, cnt = np.unique(flat, return_counts=True)
            counts_flat[uniq] += cnt.astype(np.uint32)
    context_totals = counts.sum(axis=1, dtype=np.int64)
    return counts, context_totals


def eval_bigram_nll(
    tokens: np.ndarray,
    counts: np.ndarray,
    context_totals: np.ndarray,
    vocab_size: int,
    k: float,
    chunk_size: int = 2_000_000,
) -> tuple[float, float, float, int]:
    """
    Tính (mean_nll_nats, total_nll_nats, perplexity, target_tokens) khớp NGramLM(n=2, k=k).
    Với n=2, với mọi vị trí i >= 1, ctx_start = max(block_start, i - 1) = i - 1 bất kể block_size.
    """
    n = len(tokens)
    if n < 2:
        return float("inf"), float("inf"), float("inf"), 0

    total_nll = 0.0
    m = n - 1
    kv = float(k) * float(vocab_size)
    for st in range(0, m, chunk_size):
        end = min(m, st + chunk_size)
        ctx = tokens[st:end]
        tgt = tokens[st + 1 : end + 1]
        c = counts[ctx, tgt].astype(np.float64)
        tot = context_totals[ctx].astype(np.float64)
        probs = (c + float(k)) / (tot + kv)
        total_nll -= float(np.log(probs).sum())

    mean_nll = total_nll / m
    ppl = math.exp(mean_nll)
    return mean_nll, total_nll, ppl, m


def run_bigram_suite(
    data_dir: Path,
    results_dir: Path,
    ks: Iterable[float] = (0.1, 0.01, 0.001),
    block_size: int = 512,
    force: bool = False,
) -> dict[str, dict]:
    out_wiki = results_dir / "bigram_test_wiki.json"
    out_mixed = results_dir / "bigram_test_mixed.json"
    if not force and out_wiki.exists() and out_mixed.exists():
        print(f"[SKIP] Kết quả Bigram đã tồn tại tại {results_dir}")
        return {
            "test_wiki": json.loads(out_wiki.read_text(encoding="utf-8")),
            "test": json.loads(out_mixed.read_text(encoding="utf-8")),
        }

    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    if not train_bin.exists():
        raise FileNotFoundError(f"Thiếu train.bin tại {train_bin}")
    if not val_bin.exists():
        raise FileNotFoundError(f"Thiếu val.bin tại {val_bin}")

    t0 = time.time()
    train_tokens = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_tokens = np.memmap(val_bin, dtype=np.uint16, mode="r")
    vocab_size = _resolve_vocab_size(data_dir, train_tokens)

    print(
        f"[*] Đếm Bigram trên {len(train_tokens):,} tokens (vocab={vocab_size:,})...",
        flush=True,
    )
    counts, context_totals = count_bigrams(train_tokens, vocab_size=vocab_size)
    train_sec = time.time() - t0
    print(f"[+] Đếm xong sau {train_sec:.2f}s", flush=True)

    sweep: list[dict] = []
    best_k = None
    best_val_ppl = float("inf")
    for k_val in ks:
        mean_nll, total_nll, ppl, m = eval_bigram_nll(
            val_tokens, counts, context_totals, vocab_size=vocab_size, k=float(k_val)
        )
        sweep.append(
            {
                "k": float(k_val),
                "val_nll_nats": mean_nll,
                "val_ppl": ppl,
                "target_tokens": m,
            }
        )
        print(f"    val k={k_val}: NLL={mean_nll:.4f} | PPL={ppl:.2f}", flush=True)
        if ppl < best_val_ppl:
            best_val_ppl = ppl
            best_k = float(k_val)

    assert best_k is not None
    results_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict] = {}
    for split, out_path in (("test_wiki", out_wiki), ("test", out_mixed)):
        split_bin = data_dir / f"{split}.bin"
        if not split_bin.exists():
            print(f"[WARN] Bỏ qua {split} vì không thấy {split_bin}", flush=True)
            continue
        t_eval = time.time()
        toks = np.memmap(split_bin, dtype=np.uint16, mode="r")
        mean_nll, total_nll, ppl, m = eval_bigram_nll(
            toks, counts, context_totals, vocab_size=vocab_size, k=best_k
        )
        utf8_bytes = _resolve_utf8_bytes(data_dir, split, toks)
        bpb = (total_nll / (math.log(2.0) * utf8_bytes)) if utf8_bytes else None
        eval_sec = time.time() - t_eval
        payload = {
            "name": f"bigram_{split}",
            "model_type": "ngram",
            "order": 2,
            "best_k": best_k,
            "selected_on": "val",
            "val_perplexity": best_val_ppl,
            "val_sweep": sweep,
            "context_reset_per_block": block_size,
            "vocab_size": vocab_size,
            "n_params": 0,
            "n_params_non_embedding": 0,
            "target_tokens": m,
            "utf8_bytes": utf8_bytes,
            "total_nll_nats": total_nll,
            "mean_nll_nats": mean_nll,
            "perplexity": ppl,
            "bits_per_byte": bpb,
            "train_seconds": round(train_sec, 3),
            "eval_seconds": round(eval_sec, 3),
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs[split] = payload
        bpb_str = f"{bpb:.4f}" if bpb is not None else "N/A"
        print(
            f"[OK] Bigram (k={best_k}) trên {split}: NLL={mean_nll:.4f} | PPL={ppl:.2f} | BPB={bpb_str} -> {out_path}",
            flush=True,
        )
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Chạy Baseline Bigram Add-k trên CPU cho corpus đa nguồn")
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed_multidomain"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/deep_27m_suite"))
    ap.add_argument("--ks", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    run_bigram_suite(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        ks=args.ks,
        block_size=args.block_size,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
