"""
Tải, làm sạch sâu và mã hóa Byte-Level BPE (16.384) cho corpus đa nguồn (~1,5 GB):
  - Wikipedia tiếng Việt (lọc bỏ stub bot, đuôi bài, ký tự ngoại ngữ, bảng Infobox)
  - FineWeb-2 tiếng Việt (HuggingFaceFW/fineweb-2, tập vie_Latn)
Xuất train/val/test/test_wiki (.bin uint16 + *_offsets.npy) và manifest.json.

Cách chạy:
  python scripts/data/prepare_corpus_multidomain.py --out-dir data/processed_multidomain
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

WIKI_TAIL_RE = re.compile(
    r"(?im)^\s*(?:xem thêm|tham khảo|liên kết ngoài|chú thích|đọc thêm|nguồn tham khảo|ghi chú)\s*:?\s*$"
)
NON_LATIN_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
BOT_STUB_RE = re.compile(
    r"(?i)(?:là một loài (?:bọ cánh cứng|nhện|bướm|ruồi|ốc|cá|chim|thực vật có hoa|kiến|ong|chuồn chuồn|giáp xác)"
    r"|là một tiểu hành tinh"
    r"|là một (?:xã|thị trấn|đô thị|làng|cộng đồng) (?:ở|của|thuộc) (?:tỉnh|huyện|quận|bang|vùng))"
)
VI_CHAR_RE = re.compile(
    r"[ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]",
    re.IGNORECASE,
)
NOISY_LINE_RE = re.compile(
    r"(?i)(?:https?://|www\.|@gmail|cookie|chính sách bảo mật|đăng nhập|đăng ký tài khoản)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_wiki(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if BOT_STUB_RE.search(text[:300]):
        return ""
    m = WIKI_TAIL_RE.search(text)
    if m:
        text = text[: m.start()]
    text = "".join(ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C")
    text = NON_LATIN_RE.sub("", text)
    lines = []
    for line in text.split("\n"):
        s = re.sub(r"[ \t]+", " ", line).strip()
        if s.startswith(("|", "!", "{|", "|}", "==", "* ", "#")):
            continue
        lines.append(s)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(out) < 500 or len(VI_CHAR_RE.findall(out)) < len(out) * 0.04:
        return ""
    return out


def clean_web(text: str) -> str:
    if not text or len(text) < 500 or len(text) > 25000:
        return ""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C")
    text = NON_LATIN_RE.sub("", text)
    lines = []
    for line in text.split("\n"):
        s = re.sub(r"[ \t]+", " ", line).strip()
        if not s or NOISY_LINE_RE.search(s) or s.startswith(("|", "•", "©")):
            continue
        lines.append(s)
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(out) < 500 or len(VI_CHAR_RE.findall(out)) < len(out) * 0.05:
        return ""
    return out


def download_wiki_clean(out_path: Path, target_mb: float) -> None:
    target_bytes = int(target_mb * 1024 * 1024)
    if out_path.exists() and out_path.stat().st_size >= target_bytes * 0.8:
        print(f"[SKIP] Đã có {out_path} ({out_path.stat().st_size / 1024**2:.1f} MB)")
        return
    w_bytes, w_docs = 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(4):
            shard = f"20231101.vi/train-{i:05d}-of-00004.parquet"
            print(f"[*] Tải Wiki shard {i + 1}/4: {shard}...", flush=True)
            local_pq = None
            for attempt in range(3):
                try:
                    local_pq = hf_hub_download(
                        repo_id="wikimedia/wikipedia", repo_type="dataset", filename=shard
                    )
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(f"    [Retry {attempt + 1}] Lỗi tải {shard}: {exc}", flush=True)
                    time.sleep(5)
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
                for raw in batch.column("text").to_pylist():
                    c = clean_wiki(raw)
                    if not c:
                        continue
                    entry = c + "\n<|doc_sep|>\n"
                    f.write(entry)
                    w_bytes += len(entry.encode("utf-8"))
                    w_docs += 1
                    if w_bytes >= target_bytes:
                        break
                if w_bytes >= target_bytes:
                    break
            if w_bytes >= target_bytes:
                break
    print(f"[+] Wikipedia sạch: {w_docs:,} bài ({w_bytes / 1024**2:.1f} MB)")


def download_fineweb_clean(out_path: Path, target_mb: float) -> None:
    if target_mb <= 0:
        return
    target_bytes = int(target_mb * 1024 * 1024)
    if out_path.exists() and out_path.stat().st_size >= target_bytes * 0.8:
        print(f"[SKIP] Đã có {out_path} ({out_path.stat().st_size / 1024**2:.1f} MB)")
        return
    fw_bytes, fw_docs = 0, 0
    try:
        print("[*] Đang stream HuggingFaceFW/fineweb-2 (vie_Latn)...", flush=True)
        ds = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
        with out_path.open("w", encoding="utf-8") as f:
            for row in ds:
                c = clean_web(row.get("text", ""))
                if not c:
                    continue
                entry = c + "\n<|doc_sep|>\n"
                f.write(entry)
                fw_bytes += len(entry.encode("utf-8"))
                fw_docs += 1
                if fw_docs % 25000 == 0:
                    print(f"    FineWeb-2: {fw_docs:,} bài ({fw_bytes / 1024**2:.1f} MB)", flush=True)
                if fw_bytes >= target_bytes:
                    break
        print(f"[+] FineWeb-2 sạch: {fw_docs:,} bài ({fw_bytes / 1024**2:.1f} MB)")
    except Exception as exc:
        print(f"[CẢNH BÁO] FineWeb-2 gián đoạn ({exc}); dùng tiếp phần đã tải ({fw_bytes / 1024**2:.1f} MB).")


def read_dedup_docs(path: Path) -> list[str]:
    docs, seen = [], set()
    if not path.exists() or path.stat().st_size == 0:
        return docs
    buf: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if "<|doc_sep|>" in line:
                d = "".join(buf).strip()
                buf.clear()
                if len(d) >= 500:
                    h = hashlib.md5(d.encode("utf-8")).digest()
                    if h not in seen:
                        seen.add(h)
                        docs.append(d)
            else:
                buf.append(line)
    if buf:
        d = "".join(buf).strip()
        if len(d) >= 500:
            h = hashlib.md5(d.encode("utf-8")).digest()
            if h not in seen:
                docs.append(d)
    return docs


def build_tokenized_splits(
    wiki_raw: Path,
    fw_raw: Path,
    out_dir: Path,
    vocab_size: int = 16384,
    seed: int = 42,
    tokenizer_path: Path | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    rng = random.Random(seed)
    wiki_docs = read_dedup_docs(wiki_raw)
    rng.shuffle(wiki_docs)
    fw_docs = read_dedup_docs(fw_raw)
    rng.shuffle(fw_docs)
    gc.collect()

    n_wiki_test = max(400, min(1500, int(len(wiki_docs) * 0.015)))
    test_wiki_docs = wiki_docs[:n_wiki_test]
    wiki_rest = wiki_docs[n_wiki_test:]

    paired_docs = [(d, 0) for d in wiki_rest] + [(d, 1) for d in fw_docs]
    rng.shuffle(paired_docs)
    n = len(paired_docs)
    n_val = max(500, min(3000, int(n * 0.01)))
    n_test = max(500, min(3000, int(n * 0.01)))
    train_paired = paired_docs[n_val + n_test :]
    train_sources = np.array([src for _, src in train_paired], dtype=np.uint8)
    splits = {
        "train": [doc for doc, _ in train_paired],
        "val": [doc for doc, _ in paired_docs[:n_val]],
        "test": [doc for doc, _ in paired_docs[n_val : n_val + n_test]],
        "test_wiki": test_wiki_docs,
    }
    print("[*] Số bài viết mỗi split:", {k: len(v) for k, v in splits.items()})

    if tokenizer_path is not None:
        src_tok = Path(tokenizer_path)
        if not src_tok.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {src_tok}")
        if src_tok.resolve() != tok_path.resolve():
            shutil.copy2(src_tok, tok_path)
        print(f"[*] Tái sử dụng tokenizer có sẵn: {src_tok} -> {tok_path}", flush=True)
        tok = Tokenizer.from_file(str(tok_path))
    else:
        tok = Tokenizer(BPE(unk_token=None))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|endoftext|>", "<|pad|>"],
            initial_alphabet=ByteLevel.alphabet(),
        )
        bpe_sample = splits["train"][:150000]
        print(f"[*] Huấn luyện BPE {vocab_size} trên {len(bpe_sample):,} bài train...", flush=True)
        tok.train_from_iterator(bpe_sample, trainer=trainer)
        tok.save(str(tok_path))
    eot_id = tok.token_to_id("<|endoftext|>")
    pad_id = tok.token_to_id("<|pad|>")

    manifest_splits = {}
    for name, docs in splits.items():
        bin_p = out_dir / f"{name}.bin"
        offsets = []
        total_toks, utf8_bytes = 0, 0
        with bin_p.open("wb") as fout:
            for i in range(0, len(docs), 2048):
                chunk = docs[i : i + 2048]
                encs = tok.encode_batch(chunk)
                buf = []
                for d, enc in zip(chunk, encs):
                    offsets.append(total_toks + len(buf))
                    utf8_bytes += len(d.encode("utf-8"))
                    buf.extend(enc.ids)
                    buf.append(eot_id)
                arr = np.array(buf, dtype=np.uint16)
                arr.tofile(fout)
                total_toks += len(arr)
        np.save(out_dir / f"{name}_offsets.npy", np.array(offsets, dtype=np.uint64))
        split_entry = {
            "documents": len(docs),
            "tokens": int(total_toks),
            "utf8_bytes": int(utf8_bytes),
            "file": str(bin_p).replace("\\", "/"),
            "sha256": sha256_file(bin_p),
        }
        if name == "train":
            np.save(out_dir / "train_sources.npy", train_sources)
            split_entry["wiki_docs"] = int((train_sources == 0).sum())
            split_entry["fineweb_docs"] = int((train_sources == 1).sum())
        manifest_splits[name] = split_entry
        print(f"[+] {name}.bin: {total_toks:,} tokens ({bin_p.stat().st_size / 1024**2:.1f} MB)")

    manifest = {
        "vocab_size": tok.get_vocab_size(),
        "dtype": "uint16",
        "special_tokens": {"eos_id": eot_id, "pad_id": pad_id},
        "tokenizer": {"file": str(tok_path).replace("\\", "/"), "sha256": sha256_file(tok_path)},
        "splits": manifest_splits,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Hoàn tất tiền xử lý corpus đa nguồn tại {out_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tải và xử lý corpus đa nguồn (~1,5 GB)")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed_multidomain"))
    ap.add_argument("--wiki-mb", type=float, default=650.0)
    ap.add_argument("--fineweb-mb", type=float, default=850.0)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Đường dẫn tới tokenizer.json có sẵn để tái sử dụng thay vì train BPE mới",
    )
    ap.add_argument("--keep-raw", action="store_true", help="Giữ lại file .txt thô sau khi nén .bin")
    ap.add_argument("--local-only", action="store_true", help="Chỉ dùng hai tệp văn bản sạch đã có")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    wiki_raw = args.raw_dir / "wiki_clean.txt"
    fw_raw = args.raw_dir / "fineweb_clean.txt"

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(args.out_dir)
    if args.local_only:
        for source in (wiki_raw, fw_raw):
            if not source.is_file():
                raise FileNotFoundError(source)
    else:
        download_wiki_clean(wiki_raw, args.wiki_mb)
        download_fineweb_clean(fw_raw, args.fineweb_mb)
    build_tokenized_splits(
        wiki_raw,
        fw_raw,
        args.out_dir,
        vocab_size=args.vocab_size,
        seed=args.seed,
        tokenizer_path=args.tokenizer_path,
    )

    if not args.keep_raw and not args.local_only:
        for p in (wiki_raw, fw_raw):
            if p.exists():
                p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
