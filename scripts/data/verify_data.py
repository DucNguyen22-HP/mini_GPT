import argparse
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
from tokenizers import Tokenizer

from evaluate import load_split, verify_tokenizer_sha256


DEFAULT_SPLITS = ("train", "val", "test")


def count_utf8_bytes(text: str) -> int:
    """Return the number of UTF-8 bytes in text."""
    return len(text.encode("utf-8"))


def is_nfc(text: str) -> bool:
    """Check whether text is in Unicode NFC normalized form."""
    return unicodedata.normalize("NFC", text) == text


def _read_manifest(data_dir: Path) -> dict:
    manifest_path = data_dir / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def verify_dataset(data_dir: str | Path, splits: tuple[str, ...] = DEFAULT_SPLITS) -> int:
    """Verify tokenizer sha256 and each split's tokens, sha256, vocab range, and EOS count."""
    base_dir = Path(data_dir)
    has_error = False

    try:
        manifest = _read_manifest(base_dir)
    except Exception as exc:
        print(f"[LỖI] Không đọc được manifest.json: {exc}")
        return 1

    vocab_size = int(manifest.get("vocab_size", 16384))
    eos_id = int(manifest.get("special_tokens", {}).get("eos_id", 0))

    try:
        tok_sha = verify_tokenizer_sha256(base_dir)
        print(f"[OK] tokenizer.json sha256: {tok_sha}")
    except Exception as exc:
        print(f"[LỖI] tokenizer.json sha256: {exc}")
        has_error = True

    for split in splits:
        try:
            tokens, info = load_split(base_dir, split, vocab_size=vocab_size)
            print(
                f"[OK] {split}: tokens={info['n_tokens']:,}, "
                f"sha256={info['data_sha256']}, id < {vocab_size}"
            )
        except Exception as exc:
            print(f"[LỖI] {split}: {exc}")
            has_error = True
            continue

        eos_count = int(np.count_nonzero(tokens == eos_id))
        expected_docs = int(manifest["splits"][split]["documents"])
        diff = eos_count - expected_docs
        if diff == 0:
            print(f"[OK] {split}: eos_id={eos_id} count={eos_count:,} == documents={expected_docs:,}")
        elif abs(diff) == 1:
            print(
                f"[CẢNH BÁO] {split}: eos_id={eos_id} count={eos_count:,} "
                f"lệch {diff:+d} so với documents={expected_docs:,}"
            )
        else:
            print(
                f"[LỖI] {split}: eos_id={eos_id} count={eos_count:,} "
                f"lệch {diff:+d} so với documents={expected_docs:,}"
            )
            has_error = True

    return 1 if has_error else 0


def inspect_decoded_test(data_dir: str | Path) -> None:
    """Decode test.bin without special tokens, compare UTF-8 bytes with manifest, check NFC, and print preview."""
    base_dir = Path(data_dir)
    manifest = _read_manifest(base_dir)
    vocab_size = int(manifest.get("vocab_size", 16384))
    tokens, info = load_split(base_dir, "test", vocab_size=vocab_size)

    tokenizer = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
    decoded_text = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)

    decoded_bytes = count_utf8_bytes(decoded_text)
    manifest_bytes = int(info["n_bytes"])
    diff = decoded_bytes - manifest_bytes
    abs_diff = abs(diff)
    pct_diff = (abs_diff / manifest_bytes * 100.0) if manifest_bytes else 0.0
    n_docs = int(manifest["splits"]["test"]["documents"])

    print(
        f"[INFO] test decoded UTF-8 bytes={decoded_bytes:,} vs manifest utf8_bytes={manifest_bytes:,} "
        f"| chênh lệch={diff:+,} bytes (tuyệt đối={abs_diff:,}, {pct_diff:.4f}%)"
    )
    print(
        f"[INFO] So với số document test ({n_docs:,}): "
        f"chênh lệch tuyệt đối={abs_diff:,} bytes (diff vs documents={abs_diff - n_docs:+,})"
    )

    nfc_ok = is_nfc(decoded_text)
    if nfc_ok:
        print("[OK] Văn bản giải mã test ở dạng chuẩn hóa Unicode NFC")
    else:
        print("[CẢNH BÁO] Văn bản giải mã test KHÔNG ở dạng chuẩn hóa Unicode NFC")

    print("--- 200 ký tự đầu của test.bin ---")
    print(decoded_text[:200])
    print("---------------------------------")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm tra tính toàn vẹn dữ liệu train/val/test")
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Thư mục chứa manifest.json, tokenizer.json và <split>.bin",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    exit_code = verify_dataset(args.data_dir)
    if exit_code == 0:
        inspect_decoded_test(args.data_dir)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
