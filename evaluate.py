import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from models.factory import build_model


PROTOCOL_DESCRIPTION = "contiguous non-overlapping blocks; count each next-token target once"


_SHA256_CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: str | Path, chunk_size: int = _SHA256_CHUNK_SIZE) -> str:
    """Compute SHA-256 hex digest of a file reading in 8MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: str | Path, device):
    """Load a training checkpoint on CPU with weights_only=True, move model to device in eval mode."""
    ckpt_path = Path(path)
    checkpoint_sha256 = sha256_file(ckpt_path)

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Không thể nạp checkpoint '{ckpt_path}' ở chế độ an toàn (weights_only=True): {exc}"
        ) from exc

    config = payload["config"]
    vocab_size = int(payload["vocab_size"])
    step = int(payload["step"])

    model = build_model(config["model"], vocab_size)
    model.load_state_dict(payload["model_state"])
    model.to(torch.device(device))
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    n_params_non_embedding = sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("embedding.")
    )

    meta = {
        "step": step,
        "vocab_size": vocab_size,
        "sha256": checkpoint_sha256,
        "n_params": n_params,
        "n_params_non_embedding": n_params_non_embedding,
        "config": config,
        "fingerprints": payload.get("fingerprints"),
    }
    return model, meta


def _read_manifest(data_dir: str | Path) -> dict:
    manifest_path = Path(data_dir) / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def load_split(
    data_dir: str | Path,
    split: str,
    vocab_size: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Load <split>.bin as uint16 array and validate token count, sha256, and vocab_size."""
    base_dir = Path(data_dir)
    manifest = _read_manifest(base_dir)
    splits = manifest["splits"]
    if split not in splits:
        raise ValueError(f"Split '{split}' không tồn tại trong manifest (có: {list(splits.keys())})")

    split_meta = splits[split]
    bin_path = base_dir / f"{split}.bin"
    tokens = np.fromfile(bin_path, dtype=np.uint16)

    actual_tokens = int(tokens.shape[0])
    expected_tokens = int(split_meta["tokens"])
    if actual_tokens != expected_tokens:
        raise ValueError(
            f"Số token của split '{split}' không khớp manifest: "
            f"thực tế={actual_tokens}, manifest={expected_tokens}"
        )

    actual_sha256 = sha256_file(bin_path)
    expected_sha256 = split_meta["sha256"]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 của split '{split}' không khớp manifest: "
            f"thực tế={actual_sha256}, manifest={expected_sha256}"
        )

    if vocab_size is not None and actual_tokens > 0:
        max_id = int(tokens.max())
        if max_id >= vocab_size:
            raise ValueError(
                f"Token ID trong split '{split}' vượt vocab_size: "
                f"max_id={max_id}, vocab_size={vocab_size}"
            )

    info = {
        "n_tokens": actual_tokens,
        "n_bytes": int(split_meta["utf8_bytes"]),
        "data_sha256": actual_sha256,
    }
    return tokens, info


def verify_tokenizer_sha256(data_dir: str | Path) -> str:
    """Verify tokenizer.json SHA-256 against manifest['tokenizer']['sha256']."""
    base_dir = Path(data_dir)
    manifest = _read_manifest(base_dir)
    expected_sha256 = manifest["tokenizer"]["sha256"]
    actual_sha256 = sha256_file(base_dir / "tokenizer.json")
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 của tokenizer.json không khớp manifest: "
            f"thực tế={actual_sha256}, manifest={expected_sha256}"
        )
    return actual_sha256


def verify_checkpoint_fingerprints(
    meta: dict,
    tokenizer_sha256: str,
    vocab_size: int | None,
    allow_missing: bool = False,
    train_sha256: str | None = None,
    validation_sha256: str | None = None,
) -> None:
    """Verify checkpoint vocab_size and fingerprints (tokenizer, and optional train/validation)."""
    ckpt_vocab_size = int(meta["vocab_size"])
    if vocab_size is not None and ckpt_vocab_size != int(vocab_size):
        raise ValueError(
            f"vocab_size của checkpoint ({ckpt_vocab_size}) khác với manifest ({vocab_size})"
        )

    fingerprints = meta.get("fingerprints")
    if not isinstance(fingerprints, dict) or "tokenizer" not in fingerprints:
        if allow_missing:
            print(
                "CẢNH BÁO: checkpoint không có fingerprints['tokenizer']; bỏ qua đối chiếu tokenizer.",
                file=sys.stderr,
            )
            return
        raise ValueError(
            "Checkpoint không có fingerprints['tokenizer'] (truyền --allow-missing-fingerprint để bỏ qua)"
        )

    ckpt_tokenizer_sha = fingerprints["tokenizer"]
    if ckpt_tokenizer_sha != tokenizer_sha256:
        raise ValueError(
            f"SHA-256 tokenizer trong checkpoint ({ckpt_tokenizer_sha}) "
            f"khác với dữ liệu ({tokenizer_sha256})"
        )

    if train_sha256 is not None:
        if "train" not in fingerprints:
            if allow_missing:
                print(
                    "CẢNH BÁO: checkpoint không có fingerprints['train']; bỏ qua đối chiếu file train.",
                    file=sys.stderr,
                )
            else:
                raise ValueError(
                    "Checkpoint không có fingerprints['train'] (truyền --allow-missing-fingerprint để bỏ qua)"
                )
        else:
            ckpt_train_sha = fingerprints["train"]
            if ckpt_train_sha != train_sha256:
                raise ValueError(
                    f"SHA-256 train trong checkpoint ({ckpt_train_sha}) "
                    f"khác với file train ({train_sha256})"
                )

    if validation_sha256 is not None:
        if "validation" not in fingerprints:
            if allow_missing:
                print(
                    "CẢNH BÁO: checkpoint không có fingerprints['validation']; bỏ qua đối chiếu validation.",
                    file=sys.stderr,
                )
            else:
                raise ValueError(
                    "Checkpoint không có fingerprints['validation'] (truyền --allow-missing-fingerprint để bỏ qua)"
                )
        else:
            ckpt_val_sha = fingerprints["validation"]
            if ckpt_val_sha != validation_sha256:
                raise ValueError(
                    f"SHA-256 validation trong checkpoint ({ckpt_val_sha}) "
                    f"khác với dữ liệu ({validation_sha256})"
                )


def iter_blocks(tokens, block_size: int = 256):
    """Yield non-overlapping (x, y) blocks covering all N - 1 target tokens."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    n_tokens = len(tokens)
    if n_tokens < 2:
        return

    for start in range(0, n_tokens - 1, block_size):
        end = min(start + block_size, n_tokens - 1)
        x = tokens[start:end]
        y = tokens[start + 1 : end + 1]
        yield x, y


def compute_metrics(total_nll_nats: float, n_tokens: int, n_bytes: int) -> dict[str, float]:
    """Compute mean NLL (nats/token), perplexity (PPL), and bits per byte (BPB)."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if n_bytes <= 0:
        raise ValueError("n_bytes must be positive")

    total_nll = float(total_nll_nats)
    nll_per_token = total_nll / n_tokens
    ppl = math.exp(nll_per_token)
    bpb = total_nll / (math.log(2.0) * n_bytes)
    return {
        "nll_per_token": nll_per_token,
        "ppl": ppl,
        "bpb": bpb,
    }


def nll_sum_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute total NLL in nats using float32 accumulation even for fp16 logits."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"Logits prefix shape {tuple(logits.shape[:-1])} does not match targets shape {tuple(targets.shape)}"
        )

    flat_logits = logits.reshape(-1, logits.shape[-1]).to(dtype=torch.float32)
    flat_targets = targets.reshape(-1).to(dtype=torch.long)
    per_token_nll = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    return float(per_token_nll.sum(dtype=torch.float64).item())


def _to_long_tensor(array_or_tensor) -> torch.Tensor:
    if isinstance(array_or_tensor, torch.Tensor):
        return array_or_tensor.to(dtype=torch.long)
    return torch.from_numpy(np.array(array_or_tensor, dtype=np.int64))


def evaluate_model(
    model,
    tokens,
    block_size: int,
    device,
    batch_size: int = 32,
    use_amp: bool = False,
    show_progress: bool = False,
) -> tuple[float, int]:
    """Evaluate a causal LM on non-overlapping blocks without padding."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device_obj = torch.device(device)
    amp_ctx = torch.amp.autocast(device_type=device_obj.type, enabled=True) if use_amp else nullcontext()

    n_targets = max(0, len(tokens) - 1)
    total_blocks = math.ceil(n_targets / block_size) if n_targets > 0 else 0
    processed_blocks = 0
    next_progress_pct = 10

    model.eval()
    total_nll = 0.0
    n_tokens = 0
    full_x_batch = []
    full_y_batch = []
    short_block = None

    def _run_batch(x_batch: torch.Tensor, y_batch: torch.Tensor) -> None:
        nonlocal total_nll, n_tokens, processed_blocks, next_progress_pct
        x_batch = x_batch.to(device=device_obj)
        y_batch = y_batch.to(device=device_obj)
        with amp_ctx:
            logits = model(x_batch)
        total_nll += nll_sum_from_logits(logits, y_batch)
        n_tokens += int(y_batch.numel())

        processed_blocks += int(x_batch.shape[0])
        if show_progress and total_blocks > 0:
            while next_progress_pct <= 100 and processed_blocks * 100 >= next_progress_pct * total_blocks:
                print(
                    f"Tiến độ: {next_progress_pct}% ({processed_blocks}/{total_blocks} blocks)",
                    flush=True,
                )
                next_progress_pct += 10

    with torch.no_grad():
        for x, y in iter_blocks(tokens, block_size=block_size):
            x_tensor = _to_long_tensor(x)
            y_tensor = _to_long_tensor(y)
            if x_tensor.shape[0] == block_size:
                full_x_batch.append(x_tensor)
                full_y_batch.append(y_tensor)
                if len(full_x_batch) == batch_size:
                    _run_batch(torch.stack(full_x_batch), torch.stack(full_y_batch))
                    full_x_batch.clear()
                    full_y_batch.clear()
            else:
                short_block = (x_tensor, y_tensor)

        if full_x_batch:
            _run_batch(torch.stack(full_x_batch), torch.stack(full_y_batch))

        if short_block is not None:
            short_x, short_y = short_block
            _run_batch(short_x.unsqueeze(0), short_y.unsqueeze(0))

    return total_nll, n_tokens


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def describe_device(device_obj: torch.device) -> str:
    if device_obj.type == "cuda":
        return torch.cuda.get_device_name(device_obj)
    return str(device_obj)


def build_result_payload(
    *,
    name: str,
    split: str,
    data_info: dict,
    ckpt_meta: dict,
    tokenizer_sha256: str,
    context: int,
    device_name: str,
    target_tokens: int,
    total_nll_nats: float,
    eval_seconds: float,
    partial: bool,
    train_file_sha256: str | None = None,
    train_tokens: int | None = None,
) -> dict:
    """Assemble evaluation output dictionary matching TV2 schema plus extra fields."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")

    if partial:
        mean_nll_nats = float(total_nll_nats) / target_tokens
        perplexity = math.exp(mean_nll_nats)
        bits_per_byte = None
    else:
        metrics = compute_metrics(
            total_nll_nats,
            n_tokens=target_tokens,
            n_bytes=data_info["n_bytes"],
        )
        mean_nll_nats = metrics["nll_per_token"]
        perplexity = metrics["ppl"]
        bits_per_byte = metrics["bpb"]

    payload = {
        "name": name,
        "split": split,
        "data_sha256": data_info["data_sha256"],
        "checkpoint_sha256": ckpt_meta["sha256"],
        "checkpoint_step": ckpt_meta["step"],
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": ckpt_meta["vocab_size"],
        "context": context,
        "protocol": PROTOCOL_DESCRIPTION,
        "precision": "fp32",
        "device": device_name,
        "n_params": ckpt_meta["n_params"],
        "n_params_non_embedding": ckpt_meta["n_params_non_embedding"],
        "utf8_bytes": data_info["n_bytes"],
        "target_tokens": target_tokens,
        "total_nll_nats": float(total_nll_nats),
        "mean_nll_nats": mean_nll_nats,
        "perplexity": perplexity,
        "bits_per_byte": bits_per_byte,
        "eval_seconds": float(eval_seconds),
        "partial": bool(partial),
    }
    if train_file_sha256 is not None:
        payload["train_file_sha256"] = train_file_sha256
    if train_tokens is not None:
        payload["train_tokens"] = int(train_tokens)
    return payload


def compare_with_reference(
    result: dict,
    reference: dict,
    rel_tol: float = 1e-3,
) -> tuple[bool, list[dict]]:
    """Compare total_nll_nats and perplexity against a reference dict."""
    rows = []
    for key in ("total_nll_nats", "perplexity"):
        actual = float(result[key])
        ref = float(reference[key])
        rel_diff = abs(actual - ref) / abs(ref) if ref != 0.0 else abs(actual - ref)
        rows.append(
            {
                "metric": key,
                "actual": actual,
                "reference": ref,
                "rel_diff": rel_diff,
                "matched": rel_diff < rel_tol,
            }
        )
    matched = all(row["matched"] for row in rows)
    return matched, rows


def format_comparison_report(matched: bool, rows: list[dict]) -> str:
    lines = [
        f"{'Metric':<18} | {'Actual':>18} | {'Reference':>18} | {'Rel Diff':>12}",
        "-" * 75,
    ]
    for row in rows:
        lines.append(
            f"{row['metric']:<18} | {row['actual']:>18.6f} | {row['reference']:>18.6f} | {row['rel_diff']:>12.3e}"
        )
    lines.append("KHỚP" if matched else "LỆCH")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá PPL và BPB từ checkpoint GPT")
    parser.add_argument("--checkpoint", required=True, help="Đường dẫn file checkpoint (.pt)")
    parser.add_argument("--data-dir", required=True, help="Thư mục dữ liệu chứa manifest.json và <split>.bin")
    parser.add_argument("--split", default="test", help="Tên split cần đánh giá (mặc định: test)")
    parser.add_argument("--device", default="auto", help="Thiết bị chạy: auto, cpu, cuda, ...")
    parser.add_argument("--batch-size", type=int, default=32, help="Kích thước batch (mặc định: 32)")
    parser.add_argument("--block-size", type=int, default=None, help="Context length (mặc định lấy từ config model)")
    parser.add_argument("--max-tokens", type=int, default=None, help="Giới hạn số token đầu để chạy thử")
    parser.add_argument("--out", required=True, help="Đường dẫn file JSON kết quả đầu ra")
    parser.add_argument("--name", default=None, help="Tên mô hình ghi vào JSON")
    parser.add_argument("--reference", default=None, help="Đường dẫn file JSON tham chiếu để đối chiếu")
    parser.add_argument(
        "--train-file",
        default=None,
        help="Đường dẫn file train (.bin) dùng để đối chiếu fingerprints['train'] (mặc định: <data-dir>/train.bin)",
    )
    parser.add_argument(
        "--allow-missing-fingerprint",
        action="store_true",
        help="Cho phép chạy tiếp nếu checkpoint không có fingerprints['tokenizer']",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device_obj = resolve_device(args.device)
    model, ckpt_meta = load_checkpoint(args.checkpoint, device=device_obj)
    block_size = args.block_size if args.block_size is not None else int(ckpt_meta["config"]["model"]["block_size"])

    data_dir_path = Path(args.data_dir)
    manifest = _read_manifest(data_dir_path)
    manifest_vocab_size = manifest.get("vocab_size")
    tokenizer_sha256 = verify_tokenizer_sha256(data_dir_path)

    default_train_path = data_dir_path / "train.bin"
    expected_train_sha256: str | None = None
    custom_train_file_sha256: str | None = None
    custom_train_tokens: int | None = None
    ckpt_fps = ckpt_meta.get("fingerprints")

    if args.train_file is not None:
        train_path = Path(args.train_file)
        if not train_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file train: {train_path}")
        byte_size = train_path.stat().st_size
        itemsize = np.dtype(np.uint16).itemsize
        if byte_size % itemsize != 0:
            raise ValueError(
                f"Kích thước file train '{train_path}' ({byte_size} bytes) không chia hết cho {itemsize} (uint16)"
            )
        expected_train_sha256 = sha256_file(train_path)
        if train_path.resolve() != default_train_path.resolve():
            custom_train_file_sha256 = expected_train_sha256
            custom_train_tokens = byte_size // itemsize
    elif isinstance(ckpt_fps, dict) and "train" in ckpt_fps:
        if default_train_path.exists():
            expected_train_sha256 = sha256_file(default_train_path)
        elif "train" in manifest.get("splits", {}):
            expected_train_sha256 = manifest["splits"]["train"].get("sha256")

    expected_val_sha256: str | None = None
    if isinstance(ckpt_fps, dict) and "validation" in ckpt_fps:
        val_path = data_dir_path / "val.bin"
        if val_path.exists():
            expected_val_sha256 = sha256_file(val_path)
        elif "val" in manifest.get("splits", {}):
            expected_val_sha256 = manifest["splits"]["val"].get("sha256")

    verify_checkpoint_fingerprints(
        ckpt_meta,
        tokenizer_sha256=tokenizer_sha256,
        vocab_size=manifest_vocab_size,
        allow_missing=args.allow_missing_fingerprint,
        train_sha256=expected_train_sha256,
        validation_sha256=expected_val_sha256,
    )
    tokens, data_info = load_split(data_dir_path, args.split, vocab_size=ckpt_meta["vocab_size"])

    partial = args.max_tokens is not None
    if partial:
        if args.max_tokens < 2:
            raise ValueError("--max-tokens phải >= 2 để có ít nhất 1 target token")
        tokens = tokens[: args.max_tokens]

    t0 = time.perf_counter()
    total_nll_nats, target_tokens = evaluate_model(
        model=model,
        tokens=tokens,
        block_size=block_size,
        device=device_obj,
        batch_size=args.batch_size,
        use_amp=False,
        show_progress=True,
    )
    eval_seconds = time.perf_counter() - t0

    name = args.name if args.name is not None else Path(args.checkpoint).stem
    payload = build_result_payload(
        name=name,
        split=args.split,
        data_info=data_info,
        ckpt_meta=ckpt_meta,
        tokenizer_sha256=tokenizer_sha256,
        context=block_size,
        device_name=describe_device(device_obj),
        target_tokens=target_tokens,
        total_nll_nats=total_nll_nats,
        eval_seconds=eval_seconds,
        partial=partial,
        train_file_sha256=custom_train_file_sha256,
        train_tokens=custom_train_tokens,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.reference is not None:
        with open(args.reference, "r", encoding="utf-8") as stream:
            reference = json.load(stream)
        matched, rows = compare_with_reference(payload, reference)
        print(format_comparison_report(matched, rows))
        if not matched:
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())


