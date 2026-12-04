import argparse
from collections import defaultdict
import csv
import glob
import json
from pathlib import Path
import random
import sys

import numpy as np


CRITERIA = ("fluency", "grammar", "coherence")


def _load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def make_blind_eval(
    samples_path: str | Path,
    models: list[str],
    settings: list[str],
    seed: int = 42,
    outdir: str | Path = "blind",
) -> dict[str, dict]:
    """Select one sample per (model, setting, prompt_id), shuffle, and write blind eval files."""
    model_set = set(models)
    setting_set = set(settings)
    records = _load_jsonl(samples_path)

    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for rec in records:
        m = str(rec["model"])
        s = str(rec["setting"])
        if m in model_set and s in setting_set:
            grouped[(m, s, int(rec["prompt_id"]))].append(rec)

    if not grouped:
        raise ValueError("Không tìm thấy mẫu nào khớp với models và settings đã chỉ định")

    rng = random.Random(seed)
    selected: list[dict] = []
    for key in sorted(grouped.keys()):
        candidates = sorted(grouped[key], key=lambda r: int(r["sample_idx"]))
        selected.append(rng.choice(candidates))

    rng.shuffle(selected)

    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    key_map: dict[str, dict] = {}
    items_path = out_path / "items.csv"
    template_path = out_path / "ratings_template.csv"
    key_path = out_path / "key.json"

    with (
        open(items_path, "w", encoding="utf-8", newline="") as items_f,
        open(template_path, "w", encoding="utf-8", newline="") as tmpl_f,
    ):
        items_writer = csv.writer(items_f)
        tmpl_writer = csv.writer(tmpl_f)
        items_writer.writerow(["item_id", "text"])
        tmpl_writer.writerow(["item_id", "fluency", "grammar", "coherence"])

        for idx, rec in enumerate(selected, start=1):
            item_id = f"item_{idx:03d}"
            items_writer.writerow([item_id, rec["text"]])
            tmpl_writer.writerow([item_id, "", "", ""])
            key_map[item_id] = {
                "model": str(rec["model"]),
                "setting": str(rec["setting"]),
                "prompt_id": int(rec["prompt_id"]),
                "sample_idx": int(rec["sample_idx"]),
            }

    key_path.write_text(json.dumps(key_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return key_map


def quadratic_weighted_kappa(
    y1: list[int],
    y2: list[int],
    min_rating: int = 1,
    max_rating: int = 5,
) -> float:
    """Compute Cohen's quadratic weighted kappa between two integer rating lists."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("Hai danh sách điểm phải có cùng độ dài > 0")

    n_cats = max_rating - min_rating + 1
    obs = np.zeros((n_cats, n_cats), dtype=np.float64)
    hist1 = np.zeros(n_cats, dtype=np.float64)
    hist2 = np.zeros(n_cats, dtype=np.float64)

    for a, b in zip(y1, y2):
        ia = int(a) - min_rating
        ib = int(b) - min_rating
        obs[ia, ib] += 1.0
        hist1[ia] += 1.0
        hist2[ib] += 1.0

    idx = np.arange(n_cats, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((n_cats - 1) ** 2)
    expected = np.outer(hist1, hist2) / float(len(y1))

    num = float(np.sum(weights * obs))
    den = float(np.sum(weights * expected))
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - num / den


def _expand_rating_paths(patterns: list[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for pat in patterns:
        p_str = str(pat)
        p = Path(p_str)
        if p.exists():
            paths.append(p)
        else:
            matched = sorted(Path(m) for m in glob.glob(p_str))
            if not matched:
                raise FileNotFoundError(f"Không tìm thấy file ratings khớp với '{p_str}'")
            paths.extend(matched)
    return paths


def _read_and_validate_ratings(path: Path, expected_items: set[str]) -> dict[str, dict[str, int]]:
    ratings: dict[str, dict[str, int]] = {}
    with open(path, "r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row_num, row in enumerate(reader, start=2):
            item_id = str(row.get("item_id", "")).strip()
            if item_id not in expected_items:
                raise ValueError(f"File '{path}' dòng {row_num}: item_id '{item_id}' không có trong key.json")
            if item_id in ratings:
                raise ValueError(f"File '{path}' dòng {row_num}: trùng lặp item_id '{item_id}'")

            item_scores: dict[str, int] = {}
            for crit in CRITERIA:
                raw = str(row.get(crit, "")).strip()
                if not raw:
                    raise ValueError(f"File '{path}' item '{item_id}': thiếu điểm '{crit}'")
                try:
                    val = int(raw)
                except ValueError as exc:
                    raise ValueError(
                        f"File '{path}' item '{item_id}' tiêu chí '{crit}': '{raw}' không phải số nguyên"
                    ) from exc
                if not 1 <= val <= 5:
                    raise ValueError(
                        f"File '{path}' item '{item_id}' tiêu chí '{crit}': điểm {val} ngoài khoảng [1, 5]"
                    )
                item_scores[crit] = val
            ratings[item_id] = item_scores

    missing = sorted(expected_items - set(ratings.keys()))
    if missing:
        raise ValueError(
            f"File '{path}' thiếu {len(missing)} item so với key.json (ví dụ: {missing[:5]})"
        )
    return ratings


def score_blind_eval(
    rating_paths: list[str | Path],
    key_path: str | Path,
    out_path: str | Path | None = None,
) -> dict:
    """Validate ratings, compute per-(model, setting) mean/std and pairwise QWK agreement."""
    key_map: dict[str, dict] = json.loads(Path(key_path).read_text(encoding="utf-8"))
    expected_items = set(key_map.keys())
    resolved_paths = _expand_rating_paths(rating_paths)
    if not resolved_paths:
        raise ValueError("Cần ít nhất 1 file ratings CSV")

    rater_tables = [_read_and_validate_ratings(p, expected_items) for p in resolved_paths]

    grouped_scores: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: {crit: [] for crit in CRITERIA}
    )
    for table in rater_tables:
        for item_id, scores in table.items():
            meta = key_map[item_id]
            group_key = (str(meta["model"]), str(meta["setting"]))
            for crit in CRITERIA:
                grouped_scores[group_key][crit].append(scores[crit])

    summary: list[dict] = []
    for (model_name, setting_name) in sorted(grouped_scores.keys()):
        crit_stats = {}
        for crit in CRITERIA:
            arr = np.array(grouped_scores[(model_name, setting_name)][crit], dtype=np.float64)
            crit_stats[crit] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=0)),
                "n": int(arr.size),
            }
        summary.append(
            {
                "model": model_name,
                "setting": setting_name,
                "criteria": crit_stats,
            }
        )

    sorted_items = sorted(expected_items)
    agreement: dict[str, float | None] = {}
    if len(rater_tables) >= 2:
        for crit in CRITERIA:
            pair_kappas: list[float] = []
            for i in range(len(rater_tables)):
                y1 = [rater_tables[i][item_id][crit] for item_id in sorted_items]
                for j in range(i + 1, len(rater_tables)):
                    y2 = [rater_tables[j][item_id][crit] for item_id in sorted_items]
                    pair_kappas.append(quadratic_weighted_kappa(y1, y2))
            agreement[crit] = float(np.mean(pair_kappas))
        agreement["mean_kappa"] = float(np.mean([agreement[c] for c in CRITERIA]))
    else:
        for crit in CRITERIA:
            agreement[crit] = None
        agreement["mean_kappa"] = None

    result = {
        "num_raters": len(rater_tables),
        "num_items": len(expected_items),
        "summary": summary,
        "agreement_qwk": agreement,
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Công cụ tạo bộ chấm mù và tính điểm đồng thuận")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_parser = subparsers.add_parser("make", help="Tạo items.csv, ratings_template.csv và key.json")
    make_parser.add_argument("--samples", required=True, help="Đường dẫn file JSONL mẫu")
    make_parser.add_argument("--models", required=True, help="Danh sách model cách nhau bằng dấu phẩy")
    make_parser.add_argument("--settings", required=True, help="Danh sách setting cách nhau bằng dấu phẩy")
    make_parser.add_argument("--seed", type=int, default=42, help="Seed trộn ngẫu nhiên")
    make_parser.add_argument("--outdir", default="blind", help="Thư mục đầu ra")

    score_parser = subparsers.add_parser("score", help="Chấm điểm tổng hợp và tính Quadratic Weighted Kappa")
    score_parser.add_argument("--ratings", nargs="+", required=True, help="Các file ratings CSV (hoặc glob)")
    score_parser.add_argument("--key", required=True, help="Đường dẫn blind/key.json")
    score_parser.add_argument("--out", required=True, help="Đường dẫn file JSON kết quả")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "make":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        settings = [s.strip() for s in args.settings.split(",") if s.strip()]
        key_map = make_blind_eval(
            samples_path=args.samples,
            models=models,
            settings=settings,
            seed=args.seed,
            outdir=args.outdir,
        )
        print(f"Đã tạo {len(key_map)} item chấm mù tại '{args.outdir}'")
        return 0
    if args.command == "score":
        score_blind_eval(
            rating_paths=args.ratings,
            key_path=args.key,
            out_path=args.out,
        )
        print(f"Đã ghi kết quả chấm mù tại '{args.out}'")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
