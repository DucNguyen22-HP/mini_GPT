"""Leakage audit and bits per byte on shared UTF-8 documents."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np

from scripts.evaluation.final_evidence import DEEP, KAGGLE, MULTIDOMAIN, XL_DATA, read_json, verified_paths, verify_file


def words(text):
    return unicodedata.normalize("NFC", text).casefold().split()


def doc_key(text: str) -> str:
    return " ".join(words(text))


def select_docs(docs: list[str], train_keys: set[str]) -> list[str]:
    return [doc for doc in docs if doc_key(doc) not in train_keys]


def checked_ids(tok, text: str) -> list[int]:
    ids = tok.encode(text).ids
    if not ids or 0 in ids or tok.decode(ids, skip_special_tokens=False).encode() != text.encode():
        raise ValueError("Cannot preserve document UTF-8 bytes")
    return ids


def matching_span(left, li, right, ri):
    start = 0
    while start < min(44, li, ri) and left[li - start - 1] == right[ri - start - 1]:
        start += 1
    end = 6
    while start + end < 50 and li + end < len(left) and ri + end < len(right):
        if left[li + end] != right[ri + end]:
            break
        end += 1
    return start + end >= 50


def overlap_reasons(docs, reference, *, internal=False):
    """Index 6-word anchors every 25 words, then confirm 50 contiguous words."""
    candidates = [words(doc) for doc in docs]
    by_doc = defaultdict(list)
    anchors = defaultdict(list)
    for index, parts in enumerate(candidates):
        by_doc[" ".join(parts)].append(index)
        if len(parts) >= 50:
            for i in range(0, len(parts) - 5, 25):
                anchors[tuple(parts[i:i + 6])].append((index, i))

    blocked = {}
    sources = ((str(i), doc) for i, doc in enumerate(docs)) if internal else reference
    for source, text in sources:
        parts = words(text)
        earliest = int(source) if internal else -1
        for index in by_doc.get(" ".join(parts), ()):
            if index > earliest:
                blocked.setdefault(index, f"{source}:exact")
        if len(parts) < 50:
            continue
        for i in range(len(parts) - 5):
            for index, j in anchors.get(tuple(parts[i:i + 6]), ()):
                if index > earliest and index not in blocked and matching_span(candidates[index], j, parts, i):
                    blocked[index] = f"{source}:span_50"
    return blocked


def decoded_documents(path, tokenizer, *, offsets=None):
    tokens = np.memmap(path, dtype="<u2", mode="r")
    if offsets is None:
        # Scan by chunks to avoid a full-corpus Boolean mask.
        def ends():
            for start in range(0, len(tokens), 1_000_000):
                for eos in np.flatnonzero(tokens[start:start + 1_000_000] == 0):
                    yield start + int(eos) + 1
        offsets = ends()
    start = 0
    for end in offsets:
        end = int(end)
        if end <= start or end > len(tokens) or tokens[end - 1] != 0:
            raise ValueError(f"Invalid document boundary at {end} in {path}")
        if end > start + 1:
            yield tokenizer.decode(tokens[start:end - 1].tolist(), skip_special_tokens=False)
        start = end
    if start != len(tokens):
        raise ValueError(f"Missing final EOS in {path}")


def load_model_and_tokenizer(checkpoint, tokenizer, device):
    from evaluate import load_checkpoint
    from tokenizers import Tokenizer

    model, meta = load_checkpoint(checkpoint, device)
    tok = Tokenizer.from_file(str(tokenizer))
    expected = (meta.get("fingerprints") or {}).get("tokenizer")
    if expected:
        verify_file(tokenizer, expected, "checkpoint tokenizer")
    if tok.get_vocab_size() != meta["vocab_size"] or tok.token_to_id("<|endoftext|>") != 0:
        raise ValueError(f"Invalid checkpoint vocabulary or EOS: {checkpoint}")
    return model, meta, tok


def main():
    from evaluate import compute_metrics, evaluate_model
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--model", choices=("xl_enhanced", "gpt_deep_27m"), default="gpt_deep_27m")
    parser.add_argument("--out", type=Path, help="Write the evaluation to a separate directory")
    args = parser.parse_args()
    if args.model == "xl_enhanced" and not args.out:
        parser.error("--model xl_enhanced requires --out to preserve the frozen evaluation")
    root = args.artifact_root.resolve()
    out = args.out or root / "runs/final_two_stage"
    if args.model == "xl_enhanced" and out.resolve() == (root / KAGGLE).resolve():
        parser.error("--out must differ from the frozen Kaggle evidence directory")
    xl, deep = "xl_rope_140m", args.model
    paths = {key: verified_paths(key, root) for key in (xl, deep)}
    tokenizers = {key: Tokenizer.from_file(str(paths[key][1])) for key in paths}
    xl_data = root / XL_DATA
    deep_data = root / MULTIDOMAIN
    xm = read_json(xl_data / "manifest.json")
    dm = read_json((root / MULTIDOMAIN if deep == "xl_enhanced" else root / DEEP) / "manifest.json")
    for name in ("train.bin", "train_offsets.npy"):
        verify_file(xl_data / name, xm["files"][name], name)
    for split in ("train", "test_wiki"):
        verify_file(deep_data / f"{split}.bin", dm["splits"][split]["sha256"], split)
    docs = list(decoded_documents(deep_data / "test_wiki.bin", tokenizers[deep]))
    wiki = dm["splits"]["test_wiki"]
    if len(docs) != wiki["documents"] or sum(len(s.encode()) for s in docs) != wiki["utf8_bytes"]:
        raise ValueError("Decoded Deep Wiki documents differ from the manifest")

    def reference():
        for key, iterator in (
            (xl, decoded_documents(xl_data / "train.bin", tokenizers[xl],
                                   offsets=np.load(xl_data / "train_offsets.npy")[1:])),
            (deep, decoded_documents(deep_data / "train.bin", tokenizers[deep])),
        ):
            for i, text in enumerate(iterator):
                yield f"{key}:{i}", text

    rejected = overlap_reasons(docs, reference())
    audit, kept = [], []
    all_ids = {key: [0] for key in paths}
    digest = hashlib.sha256()
    size = 0
    for i, text in enumerate(docs):
        reason = rejected.get(i)
        if reason is None:
            try:
                aligned = {key: checked_ids(tok, text) for key, tok in tokenizers.items()}
            except ValueError:
                reason = "UTF-8 round trip"
            else:
                for key, ids in aligned.items():
                    all_ids[key].extend(ids)
                    all_ids[key].append(0)
                raw = text.encode()
                digest.update(len(raw).to_bytes(8, "big"))
                digest.update(raw)
                size += len(raw)
                kept.append(i)
        audit.append({"index": i, "reason": reason, "accepted": reason is None,
                      "sha256": hashlib.sha256(text.encode()).hexdigest()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "document_audit.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in audit), encoding="utf-8")
    if not kept:
        raise ValueError("No byte-aligned independent document survived")
    rows = {}
    for key, ids in all_ids.items():
        model, meta, _ = load_model_and_tokenizer(*paths[key], args.device)
        loss, count = evaluate_model(model, np.asarray(ids, dtype=np.uint16), 256, args.device, 16)
        if count != len(ids) - 1:
            raise ValueError("Evaluation did not cover exactly the shared token sequence")
        report_key = "deep_6x512" if key == "xl_enhanced" else key
        rows[report_key] = compute_metrics(loss, count, size) | {
            "target_tokens": count, "total_nll_nats": loss, "utf8_bytes": size,
            "docs_sha256": digest.hexdigest(), "documents": len(kept), "context": 256,
            "precision": "fp32", "checkpoint_sha256": meta["sha256"],
        }
        del model
    temporary = out / "common_bpb.tmp"
    temporary.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out / "common_bpb.json")


if __name__ == "__main__":
    main()
