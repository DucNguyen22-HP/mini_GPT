"""Recreate document-start offsets for the frozen multidomain token stream."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import _read_manifest, load_split, verify_tokenizer_sha256


def write_offsets(data, split):
    manifest = _read_manifest(data)
    verify_tokenizer_sha256(data)
    tokens, _ = load_split(data, split, manifest["vocab_size"])
    eos = manifest["special_tokens"]["eos_id"]
    ends = np.flatnonzero(tokens == eos)
    if len(ends) != manifest["splits"][split]["documents"] or not len(ends) or ends[-1] != len(tokens) - 1:
        raise ValueError(f"{split}: document counts do not match EOS boundaries")
    offsets = np.concatenate(([0], ends[:-1] + 1)).astype(np.uint64)
    path = data / f"{split}_offsets.npy"
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), offsets):
            raise ValueError(f"{path} contains different offsets")
    else:
        with path.open("xb") as stream:
            np.save(stream, offsets, allow_pickle=False)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    print(write_offsets(args.data, args.split))
