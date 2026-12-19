"""Exact add-k n-gram scores with bounded memory on the 70M-token corpus."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

TOKEN_BITS = 14
SMOOTHING = (0.001, 0.01, 0.1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_prefixes(tokens, order, start, stop):
    keys = np.zeros(stop - start, dtype=np.uint64)
    for offset in range(order - 1):
        keys <<= TOKEN_BITS
        keys |= tokens[start + offset:stop + offset]
    return keys


def exact_counts(train, evaluation, order, block_size=256, chunk_size=1_000_000):
    # The longest prefix fits in 56 bits. Its target is stored separately.
    targets = np.arange(1, len(evaluation))
    begins = (targets - 1) // block_size * block_size
    prefixes = np.zeros(len(targets), dtype=np.uint64)
    for back in range(order - 1, 0, -1):
        source = targets - back
        prefixes <<= TOKEN_BITS
        prefixes |= np.where(source >= begins, evaluation[np.maximum(source, 0)], 0)
    needed_prefixes, prefix_index = np.unique(prefixes, return_inverse=True)
    pairs = (prefix_index.astype(np.int64) << TOKEN_BITS) | evaluation[1:]
    needed_pairs, pair_index = np.unique(pairs, return_inverse=True)
    prefix_counts = np.zeros(len(needed_prefixes), dtype=np.int64)
    pair_counts = np.zeros(len(needed_pairs), dtype=np.int64)
    for start in range(0, len(train) - order + 1, chunk_size):
        stop = min(start + chunk_size, len(train) - order + 1)
        keys = training_prefixes(train, order, start, stop)
        indices = np.searchsorted(needed_prefixes, keys)
        present = (indices < len(needed_prefixes)) & (
            needed_prefixes[np.minimum(indices, len(needed_prefixes) - 1)] == keys
        )
        indices = indices[present]
        prefix_counts += np.bincount(indices, minlength=len(prefix_counts))
        block_pairs = (indices << TOKEN_BITS) | train[start + order - 1:stop + order - 1][present]
        hits = np.searchsorted(needed_pairs, block_pairs)
        present = (hits < len(needed_pairs)) & (
            needed_pairs[np.minimum(hits, len(needed_pairs) - 1)] == block_pairs
        )
        pair_counts += np.bincount(hits[present], minlength=len(pair_counts))
    return pair_counts[pair_index], prefix_counts[prefix_index]


def evaluate_counts(counts, k, vocab):
    pair_counts, prefix_counts = counts
    total = float(np.sum(np.log(prefix_counts + k * vocab) - np.log(pair_counts + k)))
    return math.exp(total / len(pair_counts)), total, len(pair_counts)


def generate_samples(train, order, tokenizer, prompts):
    keys = training_prefixes(train, order, 0, len(train) - order + 1)
    by_prefix = np.argsort(keys, kind="stable")
    keys = keys[by_prefix]
    generator = np.random.default_rng(42)
    rows = []
    cache = {}
    for prompt in prompts:
        prefix = tokenizer.encode(prompt["text"]).ids
        for setting in ("greedy", "topp0.95"):
            for sample in range(1 if setting == "greedy" else 5):
                ids = prefix.copy()
                for _ in range(120):
                    history = ids[-(order - 1):]
                    key = 0
                    for token in history:
                        key = (key << TOKEN_BITS) | token
                    if key not in cache:
                        left = int(np.searchsorted(keys, np.uint64(key), side="left"))
                        right = int(np.searchsorted(keys, np.uint64(key), side="right"))
                        tokens, counts = np.unique(train[by_prefix[left:right] + order - 1], return_counts=True)
                        ranks = np.argsort(-counts, kind="stable")
                        cache[key] = tokens[ranks], counts[ranks]
                    tokens, counts = cache[key]
                    if not len(tokens):
                        following = int(generator.integers(tokenizer.get_vocab_size()))
                    elif setting == "greedy":
                        following = int(tokens[0])
                    else:
                        keep = np.searchsorted(np.cumsum(counts), 0.95 * counts.sum()) + 1
                        probs = counts[:keep] / counts[:keep].sum()
                        following = int(generator.choice(tokens[:keep], p=probs))
                    if following == 0:
                        break
                    ids.append(following)
                rows.append(dict(model="ngram", order=order, setting=setting, prompt_id=prompt["id"],
                                 sample_idx=sample, text=tokenizer.decode(ids[len(prefix):]),
                                 new_tokens=len(ids)-len(prefix)))
    return rows


def run(corpus, historic_manifest, prompts_path, output):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(historic_manifest.read_text(encoding="utf8"))
    frozen = json.loads((corpus / "manifest.json").read_text(encoding="utf8"))
    for name in ("train.bin", "val.bin", "test.bin", "tokenizer.json"):
        if digest(corpus / name) != frozen["files"][name]:
            raise ValueError(f"Corpus differs from manifest for {name}")
    for split in ("val", "test"):
        if frozen["files"][f"{split}.bin"] != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Mismatched evaluation split {split}")
    train, val, test = [np.memmap(corpus / f"{split}.bin", dtype="<u2", mode="r")
                        for split in ("train", "val", "test")]
    tokenizer = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    vocab = tokenizer.get_vocab_size()
    assert vocab == 1 << TOKEN_BITS
    settings = []
    for order in range(2, 6):
        counts = exact_counts(train, val, order)
        for k in SMOOTHING:
            perplexity, _, _ = evaluate_counts(counts, k, vocab)
            settings.append(dict(order=order, k=k, val_perplexity=perplexity))
        print(settings[-3:], flush=True)
    selected = min(settings, key=lambda r: r["val_perplexity"])
    counts = exact_counts(train, test, selected["order"])
    ppl, nll, num = evaluate_counts(counts, selected["k"], vocab)
    byte_count = manifest["splits"]["test"]["utf8_bytes"]
    result = dict(selected, name="ngram", selected_on="val", split="test", context=256,
                  target_tokens=num, utf8_bytes=byte_count, total_nll_nats=nll,
                  mean_nll_nats=nll/num, perplexity=ppl, bits_per_byte=nll/math.log(2)/byte_count,
                  data_sha256=frozen["files"]["test.bin"], tokenizer_sha256=frozen["files"]["tokenizer.json"],
                  train_sha256=frozen["files"]["train.bin"], elapsed_seconds=time.monotonic()-started)
    for name, value in (("val_grid.json", settings), ("test.json", result)):
        (output / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    prompts = json.loads(prompts_path.read_text(encoding="utf8"))
    samples = generate_samples(train, selected["order"], tokenizer, prompts)
    with (output / "samples.jsonl").open("w", encoding="utf8") as stream:
        for row in samples:
            stream.write(json.dumps(dict(row, k=selected["k"]), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("corpus", "historic_manifest", "prompts_path", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.corpus, args.historic_manifest, args.prompts_path, args.output)

