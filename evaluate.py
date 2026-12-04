from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from models.gpt import GPT


_SHA256_CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: str | Path, chunk_size: int = _SHA256_CHUNK_SIZE) -> str:
    """Compute SHA-256 hex digest of a file reading in 8MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(model_cfg: dict, vocab_size: int):
    """Instantiate a model from config['model'] without mutating the input dict."""
    kwargs = dict(model_cfg)
    model_type = kwargs.pop("type", "gpt")
    if model_type != "gpt":
        raise ValueError(f"Loại mô hình '{model_type}' chưa hỗ trợ")
    return GPT(vocab_size=vocab_size, **kwargs)


def load_checkpoint(path: str | Path, device):
    """Load a training checkpoint on CPU, move model to device in eval mode, and return (model, meta)."""
    ckpt_path = Path(path)
    checkpoint_sha256 = sha256_file(ckpt_path)

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        print(
            f"Cảnh báo: torch.load(weights_only=True) lỗi ({exc}); fallback sang weights_only=False",
            file=sys.stderr,
        )
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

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
    }
    return model, meta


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
) -> tuple[float, int]:
    """Evaluate a causal LM on non-overlapping blocks without padding."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device_obj = torch.device(device)
    amp_ctx = torch.amp.autocast(device_type=device_obj.type, enabled=True) if use_amp else nullcontext()

    model.eval()
    total_nll = 0.0
    n_tokens = 0
    full_x_batch = []
    full_y_batch = []
    short_block = None

    def _run_batch(x_batch: torch.Tensor, y_batch: torch.Tensor) -> None:
        nonlocal total_nll, n_tokens
        x_batch = x_batch.to(device=device_obj)
        y_batch = y_batch.to(device=device_obj)
        with amp_ctx:
            logits = model(x_batch)
        total_nll += nll_sum_from_logits(logits, y_batch)
        n_tokens += int(y_batch.numel())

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


