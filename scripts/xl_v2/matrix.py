"""Build matched model, data, and ablation configurations for the GPT-XL study."""

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
MILESTONES = (5000, 17090)
TOKENS_PER_STEP = 8192


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matrix(winner, stop_after, *, study_size="xl", configs=None):
    if winner not in {"rope", "learned"} or study_size not in {"l", "xl"} or stop_after not in MILESTONES:
        raise ValueError("Expected one position encoding, a GPT-L/XL study and a planned step budget")
    if configs is None:
        configs = ROOT / "configs"
    alternate = "learned" if winner == "rope" else "rope"

    def load(name, seed, corpus="train_full"):
        base = yaml.safe_load((configs / f"{name}.yaml").read_text(encoding="utf-8"))
        model, training = base["model"], base["training"]
        if name != "lstm":
            model["position_encoding"] = winner
        training.update(seed=seed, max_steps=17090, warmup_steps=500, eval_every=500)
        if model["block_size"] * training["batch_size"] * training["accumulation_steps"] != TOKENS_PER_STEP:
            raise ValueError(f"Unexpected token budget in {name}")
        return dict(id=f"{name}_s{seed}", model=model, training=training, corpus=corpus, stop_after=stop_after)

    rows = [load(f"gpt_{size}", seed) for size in ("xs", "s", "m", "l", "xl")
            for seed in ((42, 43, 44) if size in ("xs", "s", "m") else (42,))]
    rows.append(load("lstm", 42))
    reference = next(row for row in rows if row["id"] == f"gpt_{study_size}_s42")
    for fraction in (10, 30):
        rows.append(deepcopy(reference) | dict(id=f"gpt_{study_size}_data_{fraction}", corpus=f"train_{fraction}"))
    rows.append(deepcopy(reference) | dict(id=f"gpt_{study_size}_position_alt",
                                          model=reference["model"] | {"position_encoding": alternate}))
    rows.append(deepcopy(reference) | dict(id=f"gpt_{study_size}_dropout_0",
                                          model=reference["model"] | {"dropout": 0.0}))
    rows.append(load("gpt_xl", 42, "train_historical") | {"id": "gpt_xl_historical"})
    return rows


def nested_indices(records, lengths, seed):
    lengths = np.asarray(lengths, dtype=np.int64)
    if len(records) != len(lengths) or not len(lengths) or np.any(lengths <= 0):
        raise ValueError("Every record must have a positive length")
    groups = defaultdict(list)
    for index, row in enumerate(records):
        if row.get("work_group"):
            key = ("group", row["work_group"])
        elif row["source"] == "XL140 historical" and row.get("domain") == "prose":
            key = ("legacy_prose_without_work_ids", "XL140")
        else:
            key = ("document", row["id"])
        groups[key].append(index)

    strata = defaultdict(list)
    for index_list in groups.values():
        source = tuple(sorted({records[i]["source"] for i in index_list}))
        strata[source].append(index_list)

    rng = np.random.default_rng(seed)
    subsets = {10: set(), 30: set(), 100: set(range(len(records)))}
    for source in sorted(strata):
        works = strata[source]
        order = rng.permutation(len(works))
        costs = np.array([sum(lengths[works[i]]) for i in order], dtype=np.int64)
        cumulative = np.r_[0, np.cumsum(costs)]
        for pct in (10, 30):
            target = cumulative[-1] * pct / 100
            stop = int(np.abs(cumulative - target).argmin())
            for idx in order[:stop]:
                subsets[pct].update(works[idx])
    if not subsets[10] < subsets[30] < subsets[100] or not subsets[10]:
        raise ValueError("Corpus does not support three nonempty nested subsets by work")
    return {pct: np.asarray(sorted(indices), dtype=np.int64) for pct, indices in subsets.items()}


def verify_result(expected, actual):
    for name, value in expected.items():
        if actual.get(name) != value:
            raise ValueError(f"Mismatched {name}: expected {value!r}, got {actual.get(name)!r}")


def build_subsets(corpus, output, seed=42):
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    verify = ("tokenizer.json", "train.bin", "train_offsets.npy", "train_domains.npy", "sources.jsonl", "val.bin")
    for name in verify:
        if digest(corpus / name) != manifest["files"][name]:
            raise ValueError(f"Manifest hash mismatch: {name}")
    with (corpus / "sources.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    tokens = np.memmap(corpus / "train.bin", dtype="<u2", mode="r")
    offsets = np.load(corpus / "train_offsets.npy", allow_pickle=False)
    domains = np.load(corpus / "train_domains.npy", allow_pickle=False)
    lengths = np.diff(offsets)
    if (len(offsets) != len(records) + 1 or len(domains) != len(records)
            or offsets[0] != 0 or offsets[-1] != len(tokens) or np.any(tokens[offsets[1:] - 1] != 0)):
        raise ValueError("Corpus arrays do not match the source records")
    selections = nested_indices(records, lengths - 1, seed)
    result = {}
    for pct in (10, 30):
        target = output / f"train_{pct}"
        target.mkdir(parents=True, exist_ok=False)
        indices = selections[pct]
        with (target / "train.bin").open("wb") as stream:
            for index in indices:
                stream.write(tokens[offsets[index]:offsets[index + 1]].tobytes())
        np.save(target / "train_doc_indices.npy", indices)
        np.save(target / "train_offsets.npy", np.r_[0, np.cumsum(lengths[indices])])
        np.save(target / "train_domains.npy", domains[indices])
        counts = defaultdict(int)
        for idx in indices:
            counts[records[idx]["source"]] += int(lengths[idx] - 1)
        result[str(pct)] = {"documents": len(indices), "text_tokens": sum(counts.values()),
                            "text_tokens_by_source": dict(counts),
                            "files": {p.name: digest(p) for p in sorted(target.iterdir())}}
    result["100"] = {"documents": len(records), "text_tokens": int(sum(lengths - 1)),
                     "text_tokens_by_source": manifest["text_tokens_by_source"],
                     "files": {name: manifest["files"][name] for name in verify}}
    return result


def historic_arrays(historical, output):
    output.mkdir(parents=True, exist_ok=False)
    path = historical / "train.bin"
    tokens = np.memmap(path, dtype="<u2", mode="r")
    eos = np.flatnonzero(tokens == 0)
    if not len(eos) or eos[-1] != len(tokens) - 1:
        raise ValueError("Historical corpus lacks a terminal EOS")
    np.save(output / "train_offsets.npy", np.r_[0, eos + 1].astype("<i8"))
    np.save(output / "train_domains.npy", np.zeros(len(eos), dtype=np.uint8))
    return {"path": str(path), "train_sha256": digest(path), "tokens_including_eos": len(tokens)}


def prepare(corpus, historical, output, position, study_size, step, configs):
    rows = matrix(position, step, study_size=study_size, configs=configs)
    data = output / "data"
    subsets = build_subsets(corpus, data)
    historic = historic_arrays(historical, data / "train_historical")
    config_dir = output / "configs"
    config_dir.mkdir()
    for row in rows:
        tag = row["corpus"]
        location = corpus if tag == "train_full" else data / tag
        binary = historical / "train.bin" if tag == "train_historical" else location / "train.bin"
        config = {"model": row["model"], "training": row["training"], "data": {
            "tokenizer": str(corpus / "tokenizer.json"), "validation": str(corpus / "val.bin"),
            "train": str(binary), "train_offsets": str(location / "train_offsets.npy"),
            "train_domains": str(location / "train_domains.npy")}}
        file = config_dir / f'{row["id"]}.yaml'
        file.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        row.update(config_file=str(file.relative_to(output)), config_sha256=digest(file),
                   tokens_seen=row["stop_after"] * TOKENS_PER_STEP)
    record = {"position_encoding": position, "study_size": study_size, "stop_after": step,
              "corpus_manifest_sha256": digest(corpus / "manifest.json"),
              "subsets": subsets, "historical": historic, "runs": rows}
    (output / "matrix.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    parser.add_argument("--position", choices=("rope", "learned"), required=True)
    parser.add_argument("--study-size", choices=("l", "xl"), default="xl")
    parser.add_argument("--step", type=int, choices=MILESTONES, default=5000)
    args = parser.parse_args()
    result = prepare(args.corpus.resolve(), args.historical.resolve(), args.out.resolve(),
                     args.position, args.study_size, args.step, args.configs)
    print(f"Prepared {len(result['runs'])} jobs, study size {args.study_size.upper()}.")


if __name__ == "__main__":
    main()
