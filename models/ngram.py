import math
import argparse
import random
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np


class BigramNextToken:
    """Exact add-k bigram scores for the final token of each input sequence."""

    def __init__(self, tokens: np.ndarray, k: float, vocab_size: int):
        if tokens.ndim != 1 or not 0 < vocab_size <= 65536 or k <= 0 or np.max(tokens, initial=0) >= vocab_size:
            raise ValueError("Invalid token stream, vocabulary or smoothing")
        self.k = k
        self.vocab_size = vocab_size
        pairs = tokens[:-1].astype(np.uint32) * vocab_size
        pairs += tokens[1:]
        counts = np.unique(pairs, return_counts=True)
        self.targets = (counts[0] % vocab_size).astype(np.uint16)
        self.counts = counts[1]
        self.row_offsets = np.searchsorted(counts[0], np.arange(vocab_size + 1, dtype=np.uint64) * vocab_size)

    def eval(self):
        return self

    def __call__(self, input_ids):
        import torch

        final_ids = input_ids[:, -1].tolist()
        scores = np.full((len(final_ids), self.vocab_size), self.k, dtype=np.float32)
        for row, prefix in enumerate(final_ids):
            selected = slice(self.row_offsets[prefix], self.row_offsets[prefix + 1])
            scores[row, self.targets[selected]] += self.counts[selected]
        return torch.from_numpy(np.log(scores))[:, None, :].to(input_ids.device)


class NGramLM:
    """
    Mô hình ngôn ngữ N-gram (Bigram, Trigram, 4-gram, 5-gram) với Add-k Smoothing.
    Huấn luyện trực tiếp trên chuỗi Token ID (np.uint16) để so sánh 
    Perplexity công bằng với GPT và LSTM.
    """
    def __init__(self, n: int = 3, k: float = 0.01, vocab_size: int = 16384):
        self.n = n
        self.k = k
        self.vocab_size = vocab_size
        self.counts = defaultdict(Counter)
        self.context_totals = defaultdict(int)

    def train(self, tokens):
        """Huấn luyện N-gram bằng cách đếm tần suất xuất hiện."""
        n = self.n
        for i in range(len(tokens) - n + 1):
            context = tuple(tokens[i : i + n - 1])
            target = tokens[i + n - 1]
            self.counts[context][target] += 1
            self.context_totals[context] += 1

    def get_prob(self, context: tuple, token: int) -> float:
        """Tính xác suất P(token | context) với Add-k smoothing."""
        count = self.counts[context][token]
        total = self.context_totals[context]
        # P = (count + k) / (total + k * |V|)
        prob = (count + self.k) / (total + self.k * self.vocab_size)
        return prob

    def evaluate_perplexity(self, test_tokens, max_eval_tokens: int | None = None, block_size: int = 256) -> tuple[float, float, int]:
        """
        Tính (PPL, total_nll_nats, target_tokens) trên tập test.
        Reset ngữ cảnh ở đầu mỗi block 256 token không chồng lấn để khớp với GPT/LSTM.
        Token đầu tiên (index 0) không được dự đoán -> target_tokens = len(test_tokens) - 1.
        """
        if max_eval_tokens is not None and len(test_tokens) > max_eval_tokens:
            test_tokens = test_tokens[:max_eval_tokens]

        n = self.n
        total_nll = 0.0
        m = 0

        for i in range(1, len(test_tokens)):
            block_start = ((i - 1) // block_size) * block_size
            ctx_start = max(block_start, i - (n - 1))
            context = tuple(int(t) for t in test_tokens[ctx_start:i])
            if len(context) < n - 1:
                context = (0,) * (n - 1 - len(context)) + context
            target = int(test_tokens[i])
            prob = self.get_prob(context, target)
            total_nll -= math.log(prob)
            m += 1

        if m == 0:
            return float("inf"), float("inf"), 0

        cross_entropy = total_nll / m
        ppl = math.exp(cross_entropy)
        return ppl, total_nll, m

    def generate(
        self,
        prompt_tokens: list,
        max_new_tokens: int = 120,
        temperature: float = 1.0,
        top_p: float | None = None,
        greedy: bool = False,
    ) -> list:
        """Sinh chuỗi token tiếp theo từ prompt (hỗ trợ greedy, temperature, top-p)."""
        generated = list(prompt_tokens)
        n = self.n

        for _ in range(max_new_tokens):
            if len(generated) < n - 1:
                context = tuple([0] * (n - 1 - len(generated)) + generated)
            else:
                context = tuple(generated[-(n - 1):])

            counter = self.counts[context]
            if not counter:
                next_token = random.randint(0, self.vocab_size - 1)
            elif greedy or temperature <= 0.0:
                next_token = int(max(counter.items(), key=lambda kv: kv[1])[0])
            else:
                tokens = np.array(list(counter.keys()), dtype=np.int64)
                counts = np.array([counter[int(t)] for t in tokens], dtype=np.float64)
                logits = np.log(counts + 1e-10) / max(temperature, 1e-5)
                probs = np.exp(logits - np.max(logits))
                probs /= probs.sum()
                if top_p is not None and 0.0 < top_p < 1.0:
                    order = np.argsort(-probs)
                    sorted_probs = probs[order]
                    cum = np.cumsum(sorted_probs)
                    cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
                    keep_idx = order[:cutoff]
                    tokens = tokens[keep_idx]
                    probs = probs[keep_idx]
                    probs /= probs.sum()
                next_token = int(np.random.choice(tokens, p=probs))

            generated.append(next_token)
        return generated

def load_tokens_from_bin(bin_path: str):
    return np.fromfile(bin_path, dtype=np.uint16)

def run_ablation_study(train_tokens, val_tokens, test_tokens, vocab_size: int = 16384, utf8_bytes: int = 5678413):
    """Quét bậc N (2,3,4,5) và k trên tập validation, chọn cấu hình tốt nhất trên val rồi đánh giá trên test."""
    import csv
    import json
    print("\n" + "=" * 84)
    print("      QUÉT BẬC N (2,3,4,5) & k TRÊN VALIDATION (CHỐT CẤU HÌNH TỐT NHẤT CHO BẢNG 1)      ")
    print("=" * 84)
    print(f"{'Mô hình':<10} | {'k':<8} | {'Val PPL':<12} | {'Test PPL':<12} | {'Test BPB':<10}")
    print("-" * 84)

    results = []
    best = None
    for n in [2, 3, 4, 5]:
        lm = NGramLM(n=n, k=0.001, vocab_size=vocab_size)
        lm.train(train_tokens)
        for k in [0.001, 0.01, 0.1]:
            lm.k = k
            val_ppl, _, _ = lm.evaluate_perplexity(val_tokens, max_eval_tokens=None, block_size=256)
            test_ppl, total_nll, m = lm.evaluate_perplexity(test_tokens, max_eval_tokens=None, block_size=256)
            bpb = total_nll / (math.log(2) * utf8_bytes)
            name = f"{n}-gram"
            row = (name, n, k, val_ppl, test_ppl, bpb, total_nll, m)
            results.append(row)
            print(f"{name:<10} | {k:<8.3f} | {val_ppl:<12.2f} | {test_ppl:<12.2f} | {bpb:<10.4f}")
            if best is None or val_ppl < best[3]:
                best = row

    print("=" * 84)
    out_csv = Path("results/ngram.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "order", "k", "val_ppl", "test_ppl", "test_bpb", "total_nll_nats", "target_tokens"])
        for name, n, k, val_ppl, test_ppl, bpb, total_nll, m in results:
            writer.writerow([name, n, k, f"{val_ppl:.4f}", f"{test_ppl:.4f}", f"{bpb:.4f}", f"{total_nll:.4f}", m])
    print(f"[+] Đã lưu bảng quét N-gram tại: {out_csv}")

    b_name, b_n, b_k, b_val_ppl, b_test_ppl, b_bpb, b_nll, b_m = best
    print(f"[+] Cấu hình tốt nhất trên Validation: {b_name} (k={b_k}) -> Val PPL={b_val_ppl:.2f}, Test PPL={b_test_ppl:.2f}, BPB={b_bpb:.4f}")
    with open("results/ngram.json", "w", encoding="utf-8") as f:
        json.dump({
            "name": "ngram",
            "selected_on": "val",
            "order": b_n,
            "k": b_k,
            "val_perplexity": b_val_ppl,
            "context_reset_per_block": 256,
            "target_tokens": b_m,
            "utf8_bytes": utf8_bytes,
            "total_nll_nats": b_nll,
            "mean_nll_nats": b_nll / max(1, b_m),
            "perplexity": b_test_ppl,
            "bits_per_byte": b_bpb,
        }, f, ensure_ascii=False, indent=2)
    print("[+] Đã cập nhật results/ngram.json theo cấu hình tốt nhất trên Validation.")
    return results

def main():
    parser = argparse.ArgumentParser(description="Baseline 1: N-gram Language Model (Thành viên 1)")
    parser.add_argument("--n", type=int, default=3, help="Bậc của N-gram (mặc định: 3 cho Trigram)")
    parser.add_argument("--k", type=float, default=0.01, help="Hệ số làm mịn Add-k")
    parser.add_argument("--data_dir", type=str, default="data/processed", help="Thư mục chứa train.bin & test.bin")
    parser.add_argument("--prompt", type=str, default="Việt Nam là một", help="Prompt tiếng Việt mở đầu")
    parser.add_argument("--ablation", action="store_true", help="Chạy khảo sát so sánh các bậc N-gram cho báo cáo")
    parser.add_argument("--export_samples", action="store_true", help="Xuất mẫu sinh JSONL cho 20 prompt")
    args = parser.parse_args()

    train_bin = Path(args.data_dir) / "train.bin"
    val_bin = Path(args.data_dir) / "val.bin"
    test_bin = Path(args.data_dir) / "test.bin"
    tok_json = Path(args.data_dir) / "tokenizer.json"

    if not train_bin.exists() or not test_bin.exists():
        print(
            f"[!] Không tìm thấy dữ liệu tại {args.data_dir}. "
            "Tạo dữ liệu mẫu bằng python -m scripts.data.prepare_data --demo "
            "rồi dùng --data_dir data/demo/processed."
        )
        return

    train_tokens = load_tokens_from_bin(str(train_bin))
    val_tokens = load_tokens_from_bin(str(val_bin)) if val_bin.exists() else test_tokens
    test_tokens = load_tokens_from_bin(str(test_bin))

    vocab_size = 16384
    tokenizer = None
    if tok_json.exists():
        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(tok_json))
            vocab_size = len(tokenizer.get_vocab())
        except Exception:
            pass

    if args.ablation:
        run_ablation_study(train_tokens, val_tokens, test_tokens, vocab_size=vocab_size)
        return

    print(f"[*] Đang huấn luyện {args.n}-gram LM (k={args.k}) trên {len(train_tokens):,} tokens...")
    model = NGramLM(n=args.n, k=args.k, vocab_size=vocab_size)
    model.train(train_tokens)

    import json
    print("[*] Đang đánh giá Perplexity trên toàn bộ tập test (block 256, reset đầu block)...")
    ppl, total_nll, m = model.evaluate_perplexity(test_tokens, max_eval_tokens=None, block_size=256)
    utf8_bytes = 5678413
    mean_nll = total_nll / max(1, m)
    bpb = total_nll / (math.log(2) * utf8_bytes)
    print(f"[+] Kết quả Baseline {args.n}-gram -> Test PPL: {ppl:.2f} | BPB: {bpb:.4f} | total_nll: {total_nll:.2f} | target_tokens: {m:,}")

    ngram_json_path = Path("results/ngram.json")
    ngram_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ngram_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "name": "ngram",
            "order": args.n,
            "k": args.k,
            "context_reset_per_block": 256,
            "target_tokens": m,
            "utf8_bytes": utf8_bytes,
            "total_nll_nats": total_nll,
            "mean_nll_nats": mean_nll,
            "perplexity": ppl,
            "bits_per_byte": bpb,
        }, f, ensure_ascii=False, indent=2)
    print(f"[+] Đã lưu kết quả chuẩn tại: {ngram_json_path}")

    if args.export_samples and tokenizer is not None:
        prompts = json.loads(Path("prompts/prompts_vi.json").read_text(encoding="utf-8"))
        settings = [
            ("greedy", {"greedy": True, "temperature": 0.0, "top_p": None}, 1),
            ("t1.0", {"greedy": False, "temperature": 1.0, "top_p": None}, 5),
            ("topp0.95", {"greedy": False, "temperature": 1.0, "top_p": 0.95}, 5),
        ]
        out_jsonl = Path("results/ngram_samples.jsonl")
        count = 0
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for item in prompts:
                pid = item["id"]
                prompt_ids = tokenizer.encode(item["text"]).ids
                for setting_name, kw, n_samples in settings:
                    for s_idx in range(n_samples):
                        gen_ids = model.generate(prompt_ids, max_new_tokens=120, **kw)
                        row = {
                            "model": "ngram",
                            "setting": setting_name,
                            "prompt_id": pid,
                            "sample_idx": s_idx,
                            "text": tokenizer.decode(gen_ids),
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count += 1
        print(f"[+] Đã xuất {count} mẫu sinh N-gram tại: {out_jsonl}")

    if tokenizer is not None:
        try:
            prompt_ids = tokenizer.encode(args.prompt).ids
            generated_ids = model.generate(prompt_ids, max_new_tokens=30, temperature=0.7)
            generated_text = tokenizer.decode(generated_ids)
            print("\n[+] Thử nghiệm sinh văn bản:")
            print(f"    Prompt: '{args.prompt}'")
            print(f"    Kết quả {args.n}-gram sinh: '{generated_text}'")
        except Exception as e:
            print(f"[!] Lỗi decode: {e}")

if __name__ == "__main__":
    main()

