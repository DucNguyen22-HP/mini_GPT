"""Prepare a private GPT-XL training corpus from reviewed local data and approved snapshots."""

import argparse
from collections import Counter, defaultdict
from array import array
import bz2
import hashlib
from heapq import nsmallest
import json
from pathlib import Path
import re
import shutil
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from xxhash import xxh64_intdigest

from scripts.data.gdl_snapshot import gdl_candidates


def load_registry(path):
    registry = json.loads(path.read_text(encoding="utf-8"))
    if not registry or any(entry.get("approved") is not True for entry in registry.values()):
        raise ValueError("Every source in the registry must be approved")
    return registry


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def text_hash(text, seed=0):
    return xxh64_intdigest(text.encode("utf-8"), seed=seed)


def shingles(text):
    words = re.findall(r"\w+", normalized(text))
    return {text_hash(" ".join(words[i:i + 5])) for i in range(len(words) - 4)}


class DocumentFilter:
    def __init__(self):
        self.heldout_works = set()
        self.heldout_documents = set()
        self.heldout_index = defaultdict(list)
        self.heldout_sizes = []
        self.training_documents = set()
        self.training_anchors = defaultdict(list)
        self.training_signatures = []
        self.paragraphs = set()

    def protect(self, work, text):
        self.heldout_works.add(work)
        self.heldout_documents.add(text_hash(normalized(text)))
        self.paragraphs.update(text_hash(normalized(p)) for p in text.split("\n\n") if p.strip())
        signature = shingles(text)
        if len(signature) >= 12:
            index = len(self.heldout_sizes)
            self.heldout_sizes.append(len(signature))
            for shingle in signature:
                self.heldout_index[shingle].append(index)

    def reject(self, work, text, signature=None):
        if work in self.heldout_works:
            return "heldout_work"
        digest = text_hash(normalized(text))
        if digest in self.heldout_documents:
            return "heldout_document"
        if digest in self.training_documents:
            return "duplicate_document"
        if signature is None:
            signature = shingles(text)
        overlap = Counter(index for value in signature for index in self.heldout_index.get(value, ()))
        if any(count >= 12 and count * 100 >= 82 * min(len(signature), self.heldout_sizes[index])
               for index, count in overlap.items()):
            return "near_duplicate_heldout"
        return None

    def accept(self, work, text):
        signature = shingles(text)
        reason = self.reject(work, text, signature)
        if reason is not None:
            return reason
        if len(signature) >= 12:
            candidates = {idx for value in signature for idx in self.training_anchors.get(value, ())}
            for index in candidates:
                previous = self.training_signatures[index]
                required = max(12, (82 * min(len(previous), len(signature)) + 99) // 100)
                if sum(item in signature for item in previous) >= required:
                    return "near_duplicate_train"
            index = len(self.training_signatures)
            self.training_signatures.append(array("Q", signature))
            for value in nsmallest(8, signature):
                self.training_anchors[value].append(index)
        self.training_documents.add(text_hash(normalized(text)))
        return None

    def remove_duplicate_paragraphs(self, text):
        kept = []
        used = set()
        for paragraph in text.split("\n\n"):
            digest = text_hash(normalized(paragraph))
            if digest not in self.paragraphs and digest not in used and paragraph.strip():
                kept.append(paragraph)
                used.add(digest)
        return "\n\n".join(kept), used


HEADINGS = re.compile(r"^(?:tham khảo|chú thích|liên kết ngoài|xem thêm|đọc thêm|thư mục)(?:\s|$)", re.I)
MARKUP = re.compile(r"\{\{[^{}]*\}\}|\{\|.*?\|\}|<ref\b[^>]*(?:/>|>.*?</ref>)|<!--.*?-->", re.S | re.I)
INLINE_TAGS = re.compile(r"</?[a-z][^>\n]*>|\[\d+\]", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b\ufffd]")
PUNCTUATION = re.compile(r"[.?!…](?:[\s”\"’)]|$)")
ACCENTS = set("ăâđêôơưàảãáạèẻẽéẹìỉĩíịòỏõóọùủũúụỳỷỹýỵằẳẵắặầẩẫấậềểễếệồổỗốộờởỡớợừửữứự")


def wiki_paragraphs(text, *, recipe=False):
    text = unicodedata.normalize("NFC", text).replace("\r", "")
    for _ in range(5):
        next_text = MARKUP.sub("", text)
        if next_text == text:
            break
        text = next_text
    text = re.sub(r"\[\[(?:tập tin|hình|file|image|thể loại|category):[^\]]*\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[(?:[^\]\|]*\|)?([^\]]+)\]\]", r"\1", text)
    text = INLINE_TAGS.sub("", re.sub(r"'{2,5}", "", text))
    paragraphs = []
    for line in text.splitlines():
        line = " ".join(CONTROL.sub("", line).split()).strip()
        clean_label = line.strip(" =#*:")
        if HEADINGS.match(clean_label):
            break
        if recipe:
            line = line.lstrip("#*: ")
        if len(line) < (45 if recipe else 105) or line[0] in "*#|;{}<=":
            continue
        if any(mark in line for mark in ("{{", "}}", "http://", "https://", "<|endoftext|>", "<|pad|>")):
            continue
        letters = sum(c.isalpha() for c in line)
        accents = sum(c in ACCENTS for c in line.lower())
        if letters < 0.65 * len(line) or accents < 0.08 * letters:
            continue
        if not recipe and not PUNCTUATION.search(line):
            continue
        paragraphs.append(line)
    return paragraphs


def encoded_documents(path):
    data = np.fromfile(path, dtype="<u2")
    ends = np.flatnonzero(data == 0)
    if not len(ends) or ends[-1] + 1 != len(data):
        raise ValueError(f"Missing EOS at document boundary in {path}")
    start = 0
    for end in ends:
        yield data[start:end]
        start = end + 1


def historical(root):
    runs = root / "runs"
    parent = runs / "gpt_xl_clean_continue_140m_20261210" / "package" / "data"
    supplements = (
        ("VOA Tiếng Việt", runs / "xl_prose_pilot" / "voa_data_final"),
        ("ModernProse", runs / "xl_modern_prose" / "data_final"),
    )
    return parent, supplements


def locked_prompts(paths):
    prompts = set()
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            prompts.add(normalized(row.get("prompt", row.get("text"))).strip(".?!"))
    return prompts


def contains_prompt(text, prompts):
    sentences = re.split(r"[.!?\n]", text)
    return any(normalized(sentence) in prompts for sentence in sentences)


def approved_gdl(root, registry):
    if "gdl" not in registry:
        return
    catalogue = root / "runs/xl_modern_prose"
    cache = root / "runs/gpt_xl_clean_continue_140m_20261210"
    audit, rejected = Counter(), []
    for row in gdl_candidates(catalogue, cache, audit, rejected):
        text = row["text"]
        while "\n\n" in text and text.split("\n\n", 1)[0].lower().find("(english)") >= 0:
            text = text.split("\n\n", 1)[1]
        yield {
            "source": row["source"], "work": row["work"], "id": row["work_id"],
            "url": row["source_url"], "license": row["license"], "rights_url": row["rights_url"],
            "author": row["author"], "text": text, "domain": "dialogue",
        }


def wikibooks_domain(title, text):
    if not text.strip():
        return None
    name = title.casefold().strip()
    if name.startswith(("nấu ăn:", "sách nấu ăn", "ẩm thực/")):
        return "daily"
    if name.startswith(("sách trẻ em/", "sách trẻ em:", "khoa học cho trẻ em", "sách khoa học/")):
        return "explanation"
    return None


def wikibooks(path, registry):
    if "wikibooks" not in registry:
        return
    with bz2.open(path, "rb") as stream:
        for _, page in ET.iterparse(stream, events=("end",)):
            if not page.tag.endswith("}page"):
                continue
            title = page.findtext("{*}title", "")
            body = page.findtext("{*}revision/{*}text", "")
            domain = wikibooks_domain(title, body)
            if page.find("{*}redirect") is None and domain is not None:
                text = "\n\n".join(wiki_paragraphs(body, recipe=True))
                if len(text) >= 200:
                    from urllib.parse import quote
                    yield {
                        "source": "Wikibooks", "work": title, "id": "wikibooks:" + (page.findtext("{*}id") or title),
                        "work_group": "wikibooks:" + title.casefold().split("/", 1)[0].strip(),
                        "url": "https://vi.wikibooks.org/wiki/" + quote(title.replace(" ", "_")),
                        "license": registry["wikibooks"]["license"], "text": text, "domain": domain,
                    }
            page.clear()


def wikipedia(paths):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["id", "title", "url", "text"]):
            for row in batch.to_pylist():
                row["id"] = "viwiki:" + row["id"]
                yield row


def choose_wiki(row, need_explanations, need_general):
    title = row["title"]
    text = row["text"]
    if not title or not text or len(title) > 155 or title.lower().startswith(("danh sách", "bản mẫu", "thể loại")):
        return None
    paragraphs = wiki_paragraphs(text)
    if not paragraphs:
        return None
    if (need_explanations and not re.match(r"^(?:\d|[A-Z][A-Z0-9_-]+\s)", title)
            and re.search(r"\b(?:là|chỉ|gọi|nghĩa|dùng|thuộc|gồm)\b", paragraphs[0][:210], re.I)):
        lead_parts = []
        size = 0
        for paragraph in paragraphs[:8]:
            if size + len(paragraph) > 4200:
                break
            lead_parts.append(paragraph)
            size += len(paragraph) + 2
        lead = "\n\n".join(lead_parts)
        letters = sum(c.isalpha() for c in lead)
        if 250 <= len(lead) <= 4200 and len(PUNCTUATION.findall(lead)) >= 2 and letters >= len(lead) * 0.72:
            return lead, "explanation"
    if need_general and sum(len(part) for part in paragraphs) >= 420:
        return "\n\n".join(paragraphs), "wiki"
    return None


def stable_split(work):
    bucket = text_hash(work.casefold(), seed=42) % 100
    return "daily_test" if bucket >= 95 else "daily_val" if bucket >= 90 else "train"


def work_group(row):
    return row.get("work_group", row["id"])


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(args):
    registry = load_registry(args.registry)
    parent, supplements = historical(args.root)
    raw = args.root / "runs/xl_v2/raw"
    original = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    assert file_sha(parent / "tokenizer.json") == original["tokenizer"]["sha256"]
    tokenizer = Tokenizer.from_file(str(parent / "tokenizer.json"))
    prompt_guard = locked_prompts(args.prompt_file)
    filt = DocumentFilter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(parent / "tokenizer.json", out / "tokenizer.json")
    for split in ("val", "test", "clean_test"):
        shutil.copy2(parent / f"{split}.bin", out / f"{split}.bin")
    for folder, splits in [(parent, ("val", "test", "clean_test")),
                           *((folder, ("prose_val", "prose_test")) for _, folder in supplements)]:
        for split in splits:
            for index, ids in enumerate(encoded_documents(folder / f"{split}.bin")):
                filt.protect(f"{folder.name}:{split}:{index}", tokenizer.decode(ids.tolist()))
    print(f"Protected {len(filt.heldout_documents)} held-out documents", flush=True)
    rejected = Counter()
    domains = {"wiki": 0, "explanation": 1, "daily": 2, "dialogue": 3, "prose": 4}
    by_domain = Counter()
    by_source = Counter()
    docs = Counter()
    offsets = [0]
    labels = []
    for_test = []
    for_val = []
    rows = []
    added_works = set()
    sample_rng = np.random.default_rng(42)
    samples = defaultdict(list)

    with (out / "train.bin").open("wb") as train, (out / "sources.jsonl").open("w", encoding="utf-8") as provenance:
        def write(row, ids):
            name = row["domain"]
            np.asarray(ids + [0], dtype="<u2").tofile(train)
            offsets.append(offsets[-1] + len(ids) + 1)
            labels.append(domains[name])
            by_domain[name] += len(ids)
            by_source[row["source"]] += len(ids)
            docs[name] += 1
            added_works.add(row["id"])
            if "text" in row:
                sample = samples[name]
                position = int(sample_rng.integers(docs[name]))
                if len(sample) < 100:
                    sample.append({"id": row["id"], "text": row["text"][:1800]})
                elif position < 100:
                    sample[position] = {"id": row["id"], "text": row["text"][:1800]}
            provenance.write(json.dumps({k: v for k, v in row.items() if k != "text"} | {"tokens": len(ids)}, ensure_ascii=False) + "\n")

        def prepare(row):
            text = row["text"]
            if contains_prompt(text, prompt_guard):
                rejected["copied_prompt"] += 1
                return None
            reason = filt.reject(work_group(row), text)
            if reason:
                rejected[reason] += 1
                return None
            text, keys = filt.remove_duplicate_paragraphs(text)
            if len(text) < 65:
                rejected["insufficient_after_paragraph_dedup"] += 1
                return None
            return dict(row, text=text), keys

        def flush(batch):
            prepared = []
            for row in batch:
                candidate = prepare(row)
                if candidate is None:
                    continue
                current, keys = candidate
                reason = filt.accept(work_group(current), current["text"])
                if reason:
                    rejected[reason] += 1
                    continue
                filt.paragraphs.update(keys)
                prepared.append(current)
            encodings = tokenizer.encode_batch([r["text"] for r in prepared], add_special_tokens=False)
            for row, encoded in zip(prepared, encodings, strict=True):
                ids = encoded.ids
                if not ids or min(ids) < 2:
                    rejected["invalid_tokens"] += 1
                    continue
                write(row, ids)

        historical_sets = [("XL140 historical", parent / "train.bin", "wiki")]
        historical_sets.extend((name, folder / "prose_train.bin", "dialogue" if name == "ModernProse" else "prose")
                               for name, folder in supplements)
        for name, path, domain in historical_sets:
            for index, ids in enumerate(encoded_documents(path)):
                work = f"{name}:{index}"
                text = tokenizer.decode(ids.tolist())
                bucket = "prose" if name == "XL140 historical" and index >= 9000 else domain
                row = {"id": work, "source": name, "domain": bucket, "text": text}
                candidate = prepare(row)
                if candidate is None:
                    continue
                current, keys = candidate
                reason = filt.accept(work, current["text"])
                if reason:
                    rejected[reason] += 1
                    continue
                filt.paragraphs.update(keys)
                kept_ids = ids.tolist() if text == current["text"] else tokenizer.encode(current["text"]).ids
                if kept_ids and min(kept_ids) >= 2:
                    write(current, kept_ids)
            print(f"{name}: {by_source[name]:,} tokens after filtering", flush=True)

        supplemental = [
            *wikibooks(raw / "viwikibooks-latest-pages-articles.xml.bz2", registry),
            *approved_gdl(args.root, registry),
        ]
        # Reserve the held-out documents before adding the training partition.
        for row in supplemental:
            group = work_group(row)
            split = stable_split(group)
            if split == "train" or filt.reject(row["id"], row["text"]) or contains_prompt(row["text"], prompt_guard):
                continue
            filt.protect(group, row["text"])
            (for_test if split == "daily_test" else for_val).append(row)
        flush([row for row in supplemental if stable_split(work_group(row)) == "train"])
        print(f"Wikibooks and approved books: {len(supplemental):,} eligible documents, {len(for_val)}/{len(for_test)} val/test", flush=True)

        paths = sorted((raw / "wikipedia").glob("train-*.parquet"))
        if "wikipedia" not in registry or len(paths) != 4:
            raise ValueError("Expected all four approved 20231101.vi shards")
        for index, row in enumerate(wikipedia(paths), start=1):
            target_tokens = sum(by_domain.values())
            target_domain = by_domain["explanation"] + by_domain["daily"] + by_domain["dialogue"]
            if target_tokens >= args.target and target_domain >= args.focus_target:
                break
            regular_ceiling = args.target - args.focus_target
            non_focus = target_tokens - target_domain
            article = choose_wiki(row, target_domain < args.focus_target, non_focus < regular_ceiling)
            if article is not None:
                text, domain = article
                rows.append(dict(id=row["id"], work=row["title"], url=row["url"], source="Wikipedia 20231101.vi",
                                 license=registry["wikipedia"]["license"], domain=domain, text=text))
            if len(rows) >= 192:
                flush(rows)
                rows.clear()
            if index % 10000 == 0:
                print(f"Wiki scanned {index:,} | train {sum(by_domain.values()):,} | explanations {by_domain['explanation']:,}", flush=True)
        if rows:
            flush(rows)
            rows.clear()
        if sum(by_domain.values()) < args.target:
            print("Adding general Wikipedia after the explanation pass", flush=True)
            for row in wikipedia(paths):
                if sum(by_domain.values()) >= args.target:
                    break
                if row["id"] in added_works:
                    continue
                article = choose_wiki(row, False, True)
                if article is None:
                    continue
                text, domain = article
                rows.append(dict(id=row["id"], work=row["title"], url=row["url"], source="Wikipedia 20231101.vi",
                                 license=registry["wikipedia"]["license"], domain=domain, text=text))
                if len(rows) >= 192:
                    flush(rows)
                    rows.clear()
            if rows:
                flush(rows)

    np.save(out / "train_offsets.npy", np.asarray(offsets, dtype="<i8"))
    np.save(out / "train_domains.npy", np.asarray(labels, dtype="u1"))
    for split, items in (("daily_val", for_val), ("daily_test", for_test)):
        with (out / f"{split}.bin").open("wb") as stream:
            for row in items:
                ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
                if not ids or min(ids) < 2:
                    raise ValueError(f"Invalid token IDs in {split}: {row['id']}")
                np.asarray(ids + [0], dtype="<u2").tofile(stream)
        write_json(out / f"{split}_sources.json", [{k: v for k, v in row.items() if k != "text"} for row in items])
    write_json(out / "inspection_samples.json", samples)
    focus_tokens = by_domain["explanation"] + by_domain["daily"] + by_domain["dialogue"]
    manifest = {
        "tokenizer": original["tokenizer"] | {"file": "tokenizer.json"},
        "text_tokens": sum(by_domain.values()), "tokens_including_eos": offsets[-1], "docs": len(labels),
        "target_text_tokens": args.target, "target_focus_tokens": args.focus_target, "focus_tokens": focus_tokens,
        "domains": domains, "text_tokens_by_domain": by_domain, "documents_by_domain": docs,
        "text_tokens_by_source": by_source,
        "daily_val_works": len({work_group(row) for row in for_val}),
        "daily_test_works": len({work_group(row) for row in for_test}),
        "dedup": {"heldout": "full 5-word shingle index plus exact work and paragraph matches",
                  "train": "exact paragraph and document matches and 8 minimum-hash candidates per document, checked at 82% containment"},
        "rejections": rejected, "registry_sha256": file_sha(args.registry),
        "source_shas": {path.name: file_sha(path) for path in paths},
        "files": {path.name: file_sha(path) for path in out.iterdir() if path.is_file()},
        "quality_audit_status": "samples_pending_review",
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if (manifest["text_tokens"] < args.target or focus_tokens < args.focus_target
            or min(manifest["daily_val_works"], manifest["daily_test_works"]) < 20):
        raise SystemExit("Approved corpus has not reached all collection targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, action="append", default=[])
    parser.add_argument("--target", type=int, default=70_000_000)
    parser.add_argument("--focus-target", type=int, default=20_000_000)
    build(parser.parse_args())
