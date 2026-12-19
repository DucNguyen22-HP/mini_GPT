"""Plot causal attention probabilities from a verified GPT-Deep-27M checkpoint."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.evaluation.common_bpb import load_model_and_tokenizer
from scripts.evaluation.final_evidence import verified_paths


def collect_attention(model, token_ids, layer):
    attention = model.blocks[layer].attention

    def capture(_module, _inputs, output):
        projected.append(output)

    projected = []
    hook = attention.qkv.register_forward_hook(capture)
    try:
        with torch.no_grad():
            model(token_ids)
            batch, length, _ = projected[0].shape
            qkv = projected[0].reshape(batch, length, 3, attention.n_head, attention.head_size)
            q, k, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            if attention.rotary is not None:
                q, k = attention.rotary(q, k)
            scores = q @ k.transpose(-2, -1) / attention.head_size**0.5
            future = torch.ones((length, length), dtype=torch.bool, device=scores.device).triu(1)
            return scores.masked_fill(future, -torch.inf).softmax(dim=-1)[0].cpu()
    finally:
        hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default="Hà Nội là thủ đô của Việt Nam")
    args = parser.parse_args()
    model, meta, tok = load_model_and_tokenizer(*verified_paths("gpt_deep_27m", args.artifact_root), "cpu")
    ids = tok.encode(args.prompt).ids
    if not ids or len(ids) > 24:
        parser.error("The figure requires 1–24 prompt tokens")
    layer = len(model.blocks) - 1
    weights = collect_attention(model, torch.tensor([ids]), layer)
    mean = weights.mean(dim=0)
    labels = [tok.decode([token], skip_special_tokens=False).replace(" ", "␣") for token in ids]
    fig, ax = plt.subplots(figsize=(3.15, 2.45), layout="constrained")
    image = ax.imshow(mean, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ids)), labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(ids)), labels, fontsize=7)
    ax.set_xlabel("Token khóa", fontsize=8)
    ax.set_ylabel("Token truy vấn", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.05).ax.tick_params(labelsize=7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    args.out.with_suffix(".json").write_text(json.dumps({
        "checkpoint_sha256": meta["sha256"], "prompt": args.prompt, "token_ids": ids,
        "labels": labels, "layer": layer + 1, "heads": int(weights.shape[0]),
        "mean_attention": mean.tolist(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
