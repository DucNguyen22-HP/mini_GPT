"""
Mini-GPT Tiếng Việt — Ứng dụng Web & CLI Demo (Đề tài 9 - Học sâu)
Chạy: python demo.py
Mở trình duyệt tại: http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from evaluate import resolve_device
from generate import generate
from scripts.evaluation.common_bpb import load_model_and_tokenizer
from scripts.evaluation.final_evidence import MODEL_FILES, STUDY, XL_DATA, read_json, verified_paths, verify_file

ROOT = Path(__file__).resolve().parent
MODEL_REGISTRY: list[dict[str, Any]] = [
    dict(id="gpt_deep_27m", label="GPT-Deep-27M (12 × 384, RoPE)",
         short="GPT-Deep-27M", mode="continue", tier="new"),
    dict(id="xl_rope_5000", label="GPT-XL RoPE (40,96M lượt token)",
         short="GPT-XL RoPE", mode="continue", tier="base"),
    dict(id="lstm_rebuilt", label="LSTM (40,96M lượt token)",
         short="LSTM", mode="continue", tier="base"),
    dict(id="bigram", label="Bigram Add-k (corpus 70,03M token văn bản)",
         short="Bigram", mode="continue", tier="base"),
    dict(id="gpt_deep_27m_sft", label="GPT-Deep-27M SFT (18% replay)",
         short="SFT 18%", mode="qa", tier="new"),
    dict(id="gpt_deep_27m_sft_zero", label="GPT-Deep-27M SFT (0% replay)",
         short="SFT 0%", mode="qa", tier="base"),
]

SAMPLE_PROMPTS = {
    "continue": [
        {"label": "Hà Nội (Lịch sử)", "text": "Hà Nội là thủ đô của"},
        {"label": "TP. Hồ Chí Minh", "text": "Thành phố Hồ Chí Minh là"},
        {"label": "Tết Nguyên Đán", "text": "Tết Nguyên Đán là dịp"},
        {"label": "Kinh tế Việt Nam", "text": "Nền kinh tế Việt Nam trong những năm gần đây"},
        {"label": "Truyện Kiều", "text": "Truyện Kiều của đại thi hào Nguyễn Du là"},
        {"label": "Trí tuệ nhân tạo", "text": "Trí tuệ nhân tạo đang thay đổi cuộc sống hiện đại"},
    ],
    "qa": [
        {"label": "Thủ đô Việt Nam", "text": "Hà Nội là thủ đô của nước nào?"},
        {"label": "Lợi ích đọc sách", "text": "Hãy nêu một vài lợi ích của việc đọc sách mỗi ngày."},
        {"label": "Giữ gìn sức khỏe", "text": "Đưa ra lời khuyên để giữ gìn sức khỏe hàng ngày."},
        {"label": "Ý nghĩa Tết", "text": "Tết Nguyên Đán là dịp lễ gì ở Việt Nam?"},
        {"label": "Quản lý thời gian", "text": "Liệt kê 3 cách để quản lý thời gian hiệu quả."},
    ],
}


def available_pairs(ids: set[str]) -> dict[str, tuple[str, str]]:
    candidates = {
        "continue": ("xl_rope_5000", "gpt_deep_27m"),
        "baselines": ("bigram", "lstm_rebuilt"),
        "qa": ("gpt_deep_27m_sft_zero", "gpt_deep_27m_sft"),
    }
    return {mode: pair for mode, pair in candidates.items() if set(pair) <= ids}



class ModelManager:
    def __init__(self, device_str: str = "auto", artifact_root: Path = ROOT):
        self.device = resolve_device(device_str)
        self.available = []
        for model in MODEL_REGISTRY:
            model_id = model["id"]
            if model_id == "bigram":
                try:
                    scores = read_json(artifact_root / STUDY / "ngram/test.json")
                    checkpoint = artifact_root / XL_DATA / "train.bin"
                    tokenizer = artifact_root / XL_DATA / "tokenizer.json"
                    verify_file(checkpoint, scores["train_sha256"], "Bigram training stream")
                    verify_file(tokenizer, scores["tokenizer_sha256"], "Bigram tokenizer")
                    if scores["order"] != 2 or scores["k"] <= 0:
                        raise ValueError("Expected add-k bigram metadata")
                except (OSError, ValueError, KeyError) as error:
                    print(f"[{model_id}] {error}", file=sys.stderr)
                    continue
                model = model | {"bigram_k": scores["k"], "badge": f'Test PPL {scores["perplexity"]:.2f}'}
            else:
                try:
                    checkpoint, tokenizer = verified_paths(model_id, artifact_root)
                    scores = read_json(artifact_root / MODEL_FILES[model_id][2])
                    split = "Wiki test" if scores["split"] == "test_wiki" else "Test"
                    model = model | {"badge": f'{split} PPL {scores["perplexity"]:.2f}'}
                except (OSError, ValueError, KeyError) as error:
                    print(f"[{model_id}] {error}", file=sys.stderr)
                    continue
            self.available.append(model | {"path": checkpoint, "tokenizer": tokenizer})
        if not self.available:
            raise FileNotFoundError("Không tìm thấy checkpoint và tokenizer hợp lệ trong runs/")
        self._cache: dict[str, tuple[Any, dict, Any, int | None]] = {}

    def get_model(self, model_id: str) -> tuple[Any, dict, dict, Any, int | None]:
        spec = next((m for m in self.available if m["id"] == model_id), None)
        if spec is None:
            raise ValueError(f"Model '{model_id}' không khả dụng")
        if model_id not in self._cache:
            print(f"[*] Đang nạp {spec['short']} ({self.device})...", flush=True)
            if model_id == "bigram":
                import numpy as np
                from tokenizers import Tokenizer
                from models.ngram import BigramNextToken

                tok = Tokenizer.from_file(str(spec["tokenizer"]))
                tokens = np.memmap(spec["path"], dtype="<u2", mode="r")
                model = BigramNextToken(tokens, spec["bigram_k"], tok.get_vocab_size())
                meta = {"config": {"model": {"block_size": 256}}, "n_params": None, "step": None}
            else:
                model, meta, tok = load_model_and_tokenizer(spec["path"], spec["tokenizer"], self.device)
            expected = MODEL_FILES.get(model_id)
            if expected and meta["step"] != expected[3]:
                raise ValueError(f"Checkpoint step differs for {model_id}")
            eos_id = tok.token_to_id("<|endoftext|>")
            self._cache[model_id] = (model, meta, tok, eos_id)
        model, meta, tok, eos_id = self._cache[model_id]
        return model, meta, spec, tok, eos_id

    def infer(
        self,
        model_id: str,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.65,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 4,
        greedy: bool = False,
        seed: int | None = 42,
    ) -> dict[str, Any]:
        model, meta, spec, tok, eos_id = self.get_model(model_id)
        block_size = int(meta["config"]["model"]["block_size"])
        raw_prompt = prompt.strip()
        if not raw_prompt:
            raise ValueError("Vui lòng nhập nội dung mở đầu hoặc câu hỏi trước khi sinh.")

        if spec["mode"] == "qa" and not raw_prompt.startswith("### Câu hỏi:"):
            formatted_prompt = f"### Câu hỏi: {raw_prompt}\n### Trả lời:"
        else:
            formatted_prompt = raw_prompt

        prompt_ids = tok.encode(formatted_prompt).ids
        if len(prompt_ids) > block_size - 16:
            prompt_ids = prompt_ids[-(block_size - 16) :]
        if not prompt_ids:
            raise ValueError("Prompt sau khi mã hóa không hợp lệ.")

        model.eval()
        with torch.no_grad():
            ctx_tensor = torch.tensor(prompt_ids[-block_size:], dtype=torch.long, device=self.device).unsqueeze(0)
            first_logits = model(ctx_tensor)[0, -1, :].float()
            first_probs = F.softmax(first_logits, dim=-1)
            top_probs, top_ids = torch.topk(first_probs, k=min(5, first_probs.numel()))
        top_next_tokens: list[dict[str, Any]] = []
        for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
            if eos_id is not None and int(tid) == eos_id:
                tok_disp = "<EOS>"
            else:
                raw_tok = tok.decode([int(tid)], skip_special_tokens=False).replace("\r", "").replace("\n", "↵")
                tok_disp = raw_tok if raw_tok.strip() else "[khoảng trắng]"
            top_next_tokens.append({
                "id": int(tid),
                "token": tok_disp,
                "prob": round(float(p) * 100.0, 1),
            })

        t0 = time.perf_counter()
        new_ids = generate(
            model=model,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            block_size=block_size,
            temperature=temperature,
            top_k=top_k if top_k and top_k > 0 else None,
            top_p=top_p if top_p and 0 < top_p < 1.0 else None,
            greedy=greedy,
            eos_id=eos_id,
            seed=seed,
            device=self.device,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt=(spec["mode"] != "qa"),
        )
        elapsed = time.perf_counter() - t0

        clean_new = list(new_ids)
        if eos_id in clean_new:
            clean_new = clean_new[: clean_new.index(eos_id)]

        generated_only = tok.decode(clean_new, skip_special_tokens=True)
        full_text = (
            generated_only.strip()
            if spec["mode"] == "qa"
            else tok.decode(prompt_ids + clean_new, skip_special_tokens=True)
        )
        return {
            "model_id": model_id,
            "model_label": spec["label"],
            "model_short": spec["short"],
            "model_badge": spec["badge"],
            "tier": spec["tier"],
            "mode": spec["mode"],
            "n_params": meta["n_params"],
            "step": meta["step"],
            "raw_prompt": raw_prompt,
            "generated_only": generated_only,
            "full_text": full_text,
            "top_next_tokens": top_next_tokens,
            "new_tokens": len(clean_new),
            "elapsed_s": round(elapsed, 2),
            "tok_per_s": round(len(clean_new) / max(elapsed, 1e-6), 1),
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mini-GPT Tiếng Việt — Demo Trực Tiếp</title>
<style>
  :root {
    --bg: #f1f5f9;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --green: #059669;
    --green-bg: #ecfdf5;
    --green-bd: #a7f3d0;
    --soft: #f8fafc;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--ink); }

  header {
    background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    color: #fff; padding: 12px 24px;
  }
  .header-inner {
    max-width: 1080px; margin: 0 auto;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
  }
  header h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
  header p { margin: 3px 0 0; font-size: 12.5px; color: rgba(255,255,255,0.82); }
  .device-pill {
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.24);
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }

  .wrap { max-width: 1080px; margin: 14px auto 28px; padding: 0 16px; }

  /* Mode Tabs */
  .tabs {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px;
  }
  @media (max-width: 680px) { .tabs { grid-template-columns: 1fr; } }
  .tab {
    background: var(--card); border: 2px solid var(--border); border-radius: 13px;
    padding: 10px 14px; cursor: pointer; text-align: left; transition: all 0.15s ease;
  }
  .tab:hover { border-color: #93c5fd; }
  .tab.active {
    border-color: var(--primary); background: #eff6ff;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.12);
  }
  .tab-title { font-size: 14px; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 6px; }
  .tab.active .tab-title { color: var(--primary); }
  .tab-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }

  /* Main Panel */
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
  }
  .top-bar {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    flex-wrap: wrap; margin-bottom: 14px;
  }
  .model-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; flex: 1; }
  .model-wrap label { font-size: 13px; font-weight: 700; color: #334155; white-space: nowrap; }
  select.model-select {
    padding: 8px 12px; border: 1px solid var(--border); border-radius: 10px;
    font-size: 13.5px; font-weight: 600; color: var(--ink); background: var(--soft);
    min-width: 280px; outline: none;
  }
  select.model-select:focus { border-color: var(--primary); }
  .model-stat {
    font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 999px;
    background: var(--green-bg); color: var(--green); border: 1px solid var(--green-bd);
  }
  .model-stat.base { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }

  .chips-label { font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 7px; }
  .chips { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 12px; }
  .chip {
    background: #f1f5f9; color: #1e293b; border: 1px solid #cbd5e1;
    border-radius: 999px; padding: 6px 12px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: all 0.12s;
  }
  .chip:hover { background: #dbeafe; border-color: #93c5fd; color: var(--primary); }

  textarea {
    width: 100%; padding: 13px 14px; border: 1.5px solid #cbd5e1; border-radius: 12px;
    font-size: 15px; line-height: 1.55; resize: vertical; outline: none; background: #fff;
  }
  textarea:focus { border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12); }

  /* Presets + Action Row */
  .controls-row {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    flex-wrap: wrap; margin-top: 12px;
  }
  .presets { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .presets span { font-size: 12px; font-weight: 700; color: var(--muted); margin-right: 2px; }
  .preset-btn {
    background: var(--soft); border: 1px solid var(--border); color: #334155;
    border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .preset-btn.active { background: #1e293b; color: #fff; border-color: #1e293b; }

  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  button.btn-primary {
    background: var(--primary); color: #fff; border: none; border-radius: 10px;
    padding: 10px 20px; font-size: 14px; font-weight: 700; cursor: pointer;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25);
  }
  button.btn-primary:hover { background: var(--primary-hover); }
  button.btn-ghost {
    background: var(--soft); color: #334155; border: 1px solid var(--border);
    border-radius: 10px; padding: 9px 13px; font-size: 13px; font-weight: 600; cursor: pointer;
  }
  button.btn-ghost:hover { background: #e2e8f0; }
  button:disabled { opacity: 0.55; cursor: wait; }

  /* Collapsible Advanced Settings */
  details.adv {
    margin-top: 14px; border: 1px solid var(--border); border-radius: 12px;
    background: var(--soft); padding: 10px 14px;
  }
  details.adv summary {
    cursor: pointer; font-size: 13px; font-weight: 700; color: #334155; user-select: none;
  }
  .adv-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px; margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border);
  }
  .field label { display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; color: #475569; margin-bottom: 5px; }
  .field label b { color: var(--primary); }
  .field input[type="range"] { width: 100%; accent-color: var(--primary); }
  .field input[type="number"], .field select {
    width: 100%; padding: 6px 8px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; background: #fff;
  }

  /* Output Area */
  .out-section { margin-top: 18px; }
  .output-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
  .output-grid.two-col { grid-template-columns: 1fr 1fr; }
  @media (max-width: 820px) { .output-grid.two-col { grid-template-columns: 1fr; } }

  .out-card {
    background: var(--card); border: 1.5px solid var(--border); border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  }
  .out-card.new-tier { border-color: #6ee7b7; background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 38%); }
  .out-head {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    padding-bottom: 10px; margin-bottom: 12px; border-bottom: 1px solid var(--border);
  }
  .out-title { font-size: 14px; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 8px; }
  .tag-new { background: var(--green); color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 999px; }
  .tag-base { background: #64748b; color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 999px; }
  .out-meta { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 10px; }
  .copy-btn {
    background: #fff; border: 1px solid var(--border); border-radius: 7px;
    padding: 3px 9px; font-size: 11.5px; font-weight: 600; color: #334155; cursor: pointer;
  }
  .copy-btn:hover { background: #f1f5f9; }
  .out-body {
    white-space: pre-wrap; line-height: 1.72; font-size: 15.5px; color: #0f172a; min-height: 64px;
  }
  .prompt-hl { font-weight: 700; color: #1e3a8a; background: #eff6ff; padding: 1px 4px; border-radius: 4px; }
  .prob-box {
    margin-top: 12px; padding-top: 10px; border-top: 1px dashed var(--border);
  }
  .prob-title {
    font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.03em; margin-bottom: 7px;
  }
  .prob-list { display: flex; flex-wrap: wrap; gap: 8px; }
  .prob-chip {
    flex: 1 1 135px; max-width: 210px; background: var(--soft); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 8px; font-size: 12px;
  }
  .prob-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; }
  .prob-tok { font-weight: 700; color: var(--ink); white-space: pre; overflow: hidden; text-overflow: ellipsis; }
  .prob-pct { font-weight: 700; color: var(--primary); font-variant-numeric: tabular-nums; }
  .prob-bar-bg { height: 4px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .prob-bar-fill { height: 100%; background: var(--primary); border-radius: 999px; }
  .hint-bar { font-size: 12px; color: var(--muted); margin-top: 8px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px; }

  /* History */
  .history-box { margin-top: 18px; }
  .history-item {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-top: 8px; font-size: 13px; cursor: pointer;
  }
  .history-item:hover { border-color: #93c5fd; }
  .history-item small { color: var(--muted); display: block; margin-bottom: 3px; }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <h1>Mini-GPT Tiếng Việt — Demo Trực Tiếp</h1>
      <p>Đề tài 9 · Môn Học sâu · Nguyễn Đức Vũ Bảo · Lê Mạnh Cường · Nguyễn Minh Đức</p>
    </div>
    <div class="device-pill" id="deviceBadge">Đang kết nối...</div>
  </div>
</header>

<div class="wrap">
  <!-- 3 Clear Mode Tabs -->
  <div class="tabs">
    <button class="tab active" id="tabContinue" onclick="setMode('continue')">
      <div class="tab-title">1. Viết tiếp văn bản</div>
      <div class="tab-sub">Chế độ Pretrain — sinh tiếp đoạn văn tiếng Việt từ câu mở đầu</div>
    </button>
    <button class="tab" id="tabQa" onclick="setMode('qa')">
      <div class="tab-title">2. Hỏi – Đáp (SFT)</div>
      <div class="tab-sub">Chế độ Instruction-Tuning — đặt câu hỏi tiếng Việt trực tiếp</div>
    </button>
    <button class="tab" id="tabCompare" onclick="setMode('compare')">
      <div class="tab-title">3. So sánh song song</div>
      <div class="tab-sub">Dùng cùng prompt và thiết lập sinh cho hai mô hình</div>
    </button>
  </div>

  <!-- Main Input Card -->
  <div class="card">
    <div class="top-bar" id="singleModelBar">
      <div class="model-wrap">
        <label for="modelSelect">Mô hình:</label>
        <select id="modelSelect" class="model-select" onchange="updateModelBadge()"></select>
        <span class="model-stat" id="modelBadge"></span>
      </div>
    </div>

    <div class="top-bar" id="compareTypeBar" style="display:none;">
      <div class="model-wrap">
        <label>Cặp mô hình so sánh:</label>
        <select id="comparePair" class="model-select" onchange="renderChips()"></select>
      </div>
    </div>

    <div class="chips-label">Ví dụ bấm nhanh (1 chạm):</div>
    <div class="chips" id="promptChips"></div>

    <textarea id="promptInput" rows="3" placeholder="Nhập câu mở đầu tiếng Việt..."></textarea>

    <div class="controls-row">
      <div class="presets">
        <span>Kiểu sinh:</span>
        <button class="preset-btn active" id="preBalanced" onclick="applyPreset('balanced')">Cân bằng (Khuyên dùng)</button>
        <button class="preset-btn" id="preSafe" onclick="applyPreset('safe')">An toàn (Ít bịa)</button>
        <button class="preset-btn" id="preCreative" onclick="applyPreset('creative')">Sáng tạo</button>
        <button class="preset-btn" id="preGreedy" onclick="applyPreset('greedy')">Greedy (Thử lặp)</button>
      </div>

      <div class="actions">
        <button class="btn-ghost" onclick="clearPrompt()">Xóa</button>
        <button class="btn-primary" id="runBtn" onclick="executeRun()">Sinh văn bản</button>
      </div>
    </div>

    <div class="hint-bar">
      <span>Mẹo: Nhấn <b>Ctrl + Enter</b> để sinh nhanh. Với tên riêng hãy viết hoa chuẩn (vd: <i>Hà Nội, Việt Nam</i>).</span>
      <span id="presetSummary">T=0.65 · Top-k=40 · Top-p=0.90 · Rep=1.15 · 4-gram · Seed=Ngẫu nhiên</span>
    </div>

    <!-- Collapsible Advanced Controls -->
    <details class="adv">
      <summary>Tùy chỉnh tham số Sampling nâng cao (Temperature, Top-k, Top-p, Repetition Penalty, Seed)</summary>
      <div class="adv-grid">
        <div class="field">
          <label><span>Temperature</span><b id="tempVal">0.65</b></label>
          <input type="range" id="temperature" min="0.1" max="1.4" step="0.05" value="0.65" oninput="syncSliders()" />
        </div>
        <div class="field">
          <label><span>Top-k</span><b id="topkVal">40</b></label>
          <input type="range" id="topK" min="0" max="100" step="5" value="40" oninput="syncSliders()" />
        </div>
        <div class="field">
          <label><span>Top-p (Nucleus)</span><b id="toppVal">0.90</b></label>
          <input type="range" id="topP" min="0.50" max="1.00" step="0.05" value="0.90" oninput="syncSliders()" />
        </div>
        <div class="field">
          <label><span>Repetition Penalty</span><b id="repVal">1.15</b></label>
          <input type="range" id="repPen" min="1.00" max="1.50" step="0.05" value="1.15" oninput="syncSliders()" />
        </div>
        <div class="field">
          <label><span>Độ dài tối đa (tokens)</span><b id="maxTokVal">100</b></label>
          <input type="range" id="maxTokens" min="30" max="200" step="10" value="100" oninput="syncSliders()" />
        </div>
        <div class="field">
          <label><span>Chặn lặp N-gram</span></label>
          <select id="noRepeatNgram" onchange="syncSliders()">
            <option value="4" selected>4-gram (Khuyến nghị)</option>
            <option value="3">3-gram (Chặt hơn)</option>
            <option value="0">Tắt (0)</option>
          </select>
        </div>
        <div class="field">
          <label><span>Seed (trống = ngẫu nhiên)</span></label>
          <input type="number" id="seed" value="" placeholder="Ngẫu nhiên mỗi lần" oninput="syncSliders()" />
        </div>
        <div class="field" style="display:flex; align-items:center; gap:8px; padding-top:18px;">
          <input type="checkbox" id="greedy" onchange="syncSliders()" />
          <label for="greedy" style="margin:0; cursor:pointer;">Greedy (Argmax)</label>
        </div>
      </div>
    </details>
  </div>

  <!-- Output Section -->
  <div class="out-section">
    <div class="output-grid" id="outputGrid">
      <div class="out-card">
        <div class="out-head">
          <div class="out-title">Kết quả sinh văn bản</div>
          <div class="out-meta">Sẵn sàng</div>
        </div>
        <div class="out-body" style="color:var(--muted);">Chọn một ví dụ bên trên hoặc nhập prompt tiếng Việt rồi bấm <b>“Sinh văn bản”</b> (hoặc <b>Ctrl + Enter</b>).</div>
      </div>
    </div>
  </div>

  <!-- Recent History -->
  <div class="history-box" id="historyBox" style="display:none;">
    <details>
      <summary style="cursor:pointer; font-size:13px; font-weight:700; color:#475569;">Lịch sử chạy gần đây (<span id="histCount">0</span>)</summary>
      <div id="historyList"></div>
    </details>
  </div>
</div>

<script>
let allModels = [];
let allSamples = {continue: [], qa: []};
let currentMode = 'continue';
let comparePairs = {};
let historyItems = [];

const PRESETS = {
  balanced: { t: 0.65, k: 40, p: 0.90, r: 1.15, nr: '4', g: false, btn: 'preBalanced' },
  safe:     { t: 0.45, k: 20, p: 0.85, r: 1.15, nr: '4', g: false, btn: 'preSafe' },
  creative: { t: 0.90, k: 50, p: 0.95, r: 1.10, nr: '4', g: false, btn: 'preCreative' },
  greedy:   { t: 1.00, k: 0,  p: 1.00, r: 1.00, nr: '0', g: true,  btn: 'preGreedy' },
};

async function init() {
  const res = await fetch('/api/info');
  const data = await res.json();
  document.getElementById('deviceBadge').textContent = 'GPU / Thiết bị: ' + data.device.toUpperCase();
  allModels = data.models;
  allSamples = data.samples;
  comparePairs = data.compare_pairs;
  document.getElementById('tabCompare').hidden = !Object.keys(comparePairs).length;
  document.getElementById('tabContinue').hidden = !allModels.some(m => m.mode === 'continue');
  document.getElementById('tabQa').hidden = !allModels.some(m => m.mode === 'qa');
  const pairSelect = document.getElementById('comparePair');
  pairSelect.replaceChildren();
  for (const key of Object.keys(comparePairs)) {
    const names = comparePairs[key].map(id => allModels.find(m => m.id === id).short);
    pairSelect.add(new Option(names.join(' / '), key));
  }
  setMode(allModels.some(m => m.mode === 'continue') ? 'continue' : 'qa');
  syncSliders(false);
}

function setMode(mode) {
  currentMode = mode;
  document.getElementById('tabContinue').classList.toggle('active', mode === 'continue');
  document.getElementById('tabQa').classList.toggle('active', mode === 'qa');
  document.getElementById('tabCompare').classList.toggle('active', mode === 'compare');

  const isCompare = (mode === 'compare');
  document.getElementById('singleModelBar').style.display = isCompare ? 'none' : 'flex';
  document.getElementById('compareTypeBar').style.display = isCompare ? 'flex' : 'none';
  document.getElementById('runBtn').textContent = isCompare ? 'So sánh ngay' : (mode === 'qa' ? 'Trả lời câu hỏi' : 'Sinh văn bản');

  if (!isCompare) {
    const sel = document.getElementById('modelSelect');
    sel.innerHTML = '';
    const filtered = allModels.filter(m => m.mode === mode);
    const list = filtered.length ? filtered : allModels;
    list.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.id; opt.textContent = m.label;
      sel.appendChild(opt);
    });
    updateModelBadge();
  }
  renderChips();
}

function updateModelBadge() {
  const id = document.getElementById('modelSelect').value;
  const m = allModels.find(x => x.id === id);
  const badge = document.getElementById('modelBadge');
  if (!m) { badge.style.display = 'none'; return; }
  badge.style.display = 'inline-block';
  badge.textContent = m.badge;
  badge.className = 'model-stat' + (m.tier === 'base' ? ' base' : '');
}

function activeSampleKey() {
  if (currentMode === 'compare') return document.getElementById('comparePair').value.startsWith('qa') ? 'qa' : 'continue';
  return currentMode;
}

function renderChips() {
  const key = activeSampleKey();
  const chips = document.getElementById('promptChips');
  chips.innerHTML = '';
  const list = allSamples[key] || [];
  list.forEach(s => {
    const b = document.createElement('button');
    b.className = 'chip'; b.textContent = s.label;
    b.onclick = () => { document.getElementById('promptInput').value = s.text; };
    chips.appendChild(b);
  });
  const inp = document.getElementById('promptInput');
  inp.placeholder = key === 'qa' ? 'Nhập câu hỏi tiếng Việt (vd: Hà Nội là thủ đô của nước nào?)...' : 'Nhập câu mở đầu tiếng Việt...';
  if (list.length && !inp.value.trim()) {
    inp.value = list[0].text;
  } else if (list.length) {
    const allTexts = [...allSamples.continue, ...allSamples.qa].map(x => x.text);
    if (allTexts.includes(inp.value.trim())) inp.value = list[0].text;
  }
}

function applyPreset(name) {
  const p = PRESETS[name];
  document.getElementById('temperature').value = p.t;
  document.getElementById('topK').value = p.k;
  document.getElementById('topP').value = p.p;
  document.getElementById('repPen').value = p.r;
  document.getElementById('noRepeatNgram').value = p.nr;
  document.getElementById('greedy').checked = p.g;
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(p.btn).classList.add('active');
  syncSliders(false);
}

function syncSliders(clearPresetHighlight = true) {
  const t = Number(document.getElementById('temperature').value).toFixed(2);
  const k = document.getElementById('topK').value;
  const p = Number(document.getElementById('topP').value).toFixed(2);
  const r = Number(document.getElementById('repPen').value).toFixed(2);
  const mx = document.getElementById('maxTokens').value;
  const nr = document.getElementById('noRepeatNgram').value;
  const seedRaw = document.getElementById('seed').value.trim();
  const seedLabel = seedRaw === '' ? 'Ngẫu nhiên' : seedRaw;
  const g = document.getElementById('greedy').checked;

  document.getElementById('tempVal').textContent = t;
  document.getElementById('topkVal').textContent = k;
  document.getElementById('toppVal').textContent = p;
  document.getElementById('repVal').textContent = r;
  document.getElementById('maxTokVal').textContent = mx;

  document.getElementById('presetSummary').textContent = g
    ? `Greedy (argmax) · Max=${mx}`
    : `T=${t} · Top-k=${k} · Top-p=${p} · Rep=${r} · ${nr === '0' ? 'No-ngram' : nr + '-gram'} · Seed=${seedLabel}`;

  if (clearPresetHighlight) {
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
  }
}

function getParams(modelId) {
  const seedRaw = document.getElementById('seed').value.trim();
  return {
    model_id: modelId,
    prompt: document.getElementById('promptInput').value,
    temperature: Number(document.getElementById('temperature').value),
    top_k: Number(document.getElementById('topK').value),
    top_p: Number(document.getElementById('topP').value),
    repetition_penalty: Number(document.getElementById('repPen').value),
    no_repeat_ngram_size: Number(document.getElementById('noRepeatNgram').value),
    max_new_tokens: Number(document.getElementById('maxTokens').value),
    seed: seedRaw === '' ? null : Number(seedRaw),
    greedy: document.getElementById('greedy').checked,
  };
}

function setBusy(b) {
  document.getElementById('runBtn').disabled = b;
}

function clearPrompt() {
  document.getElementById('promptInput').value = '';
  document.getElementById('promptInput').focus();
}

async function callGen(params) {
  const res = await fetch('/api/generate', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(params)
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Lỗi sinh văn bản');
  return data;
}

function formatBody(d) {
  if (d.mode === 'qa') {
    return escapeHtml(d.full_text || '(Mô hình không sinh thêm ký tự)');
  }
  return `<span class="prompt-hl">${escapeHtml(d.raw_prompt)}</span>${escapeHtml(d.generated_only)}`;
}

function renderProbs(items) {
  if (!items || !items.length) return '';
  const chips = items.map(it => `
    <div class="prob-chip">
      <div class="prob-row">
        <span class="prob-tok">${escapeHtml(it.token)}</span>
        <span class="prob-pct">${it.prob.toFixed(1)}%</span>
      </div>
      <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${Math.min(100, Math.max(2, it.prob))}%"></div></div>
    </div>`).join('');
  return `<div class="prob-box">
    <div class="prob-title">Phân phối xác suất Top-5 token tiếp theo ngay sau prompt</div>
    <div class="prob-list">${chips}</div>
  </div>`;
}

function renderCard(d, idx) {
  const isNew = d.tier === 'new';
  const tag = isNew ? '<span class="tag-new">Cải tiến</span>' : '<span class="tag-base">Cơ sở 120MB</span>';
  const copyId = 'copyText_' + idx + '_' + Date.now();
  window[copyId] = d.full_text;
  return `<div class="out-card ${isNew ? 'new-tier' : ''}">
    <div class="out-head">
      <div class="out-title">${tag} ${escapeHtml(d.model_short)}</div>
      <div class="out-meta">
        <span>${d.new_tokens} tok · ${d.elapsed_s}s (${d.tok_per_s} tok/s)</span>
        <button class="copy-btn" onclick="copyText('${copyId}', this)">Sao chép</button>
      </div>
    </div>
    <div class="out-body">${formatBody(d)}</div>
    ${renderProbs(d.top_next_tokens)}
  </div>`;
}

function copyText(key, btn) {
  navigator.clipboard.writeText(window[key] || '');
  btn.textContent = 'Đã chép!';
  setTimeout(() => { btn.textContent = 'Sao chép'; }, 1200);
}

function pushHistory(prompt, label, text) {
  historyItems.unshift({ prompt, label, text });
  if (historyItems.length > 5) historyItems.pop();
  document.getElementById('historyBox').style.display = 'block';
  document.getElementById('histCount').textContent = historyItems.length;
  document.getElementById('historyList').innerHTML = historyItems.map((h, i) => `
    <div class="history-item" onclick="document.getElementById('promptInput').value = historyItems[${i}].prompt">
      <small>${escapeHtml(h.label)} · Prompt: "${escapeHtml(h.prompt)}"</small>
      <div>${escapeHtml(h.text.slice(0, 180))}${h.text.length > 180 ? '...' : ''}</div>
    </div>`).join('');
}

async function executeRun() {
  setBusy(true);
  const grid = document.getElementById('outputGrid');
  try {
    if (currentMode === 'compare') {
      const pair = document.getElementById('comparePair').value;
      if (!comparePairs[pair]) throw new Error('Chưa đủ mô hình cho cặp so sánh');
      const [baseId, newId] = comparePairs[pair];
      grid.className = 'output-grid two-col';
      grid.innerHTML = [baseId, newId].map(id => {
        const name = escapeHtml(allModels.find(m => m.id === id).short);
        return `<div class="out-card"><div class="out-body">Đang chạy ${name}…</div></div>`;
      }).join('');
      const [r1, r2] = [await callGen(getParams(baseId)), await callGen(getParams(newId))];
      grid.innerHTML = renderCard(r1, 1) + renderCard(r2, 2);
      pushHistory(r2.raw_prompt, 'So sánh: ' + r1.model_short + ' vs ' + r2.model_short, r2.full_text);
    } else {
      grid.className = 'output-grid';
      grid.innerHTML = '<div class="out-card"><div class="out-body" style="color:var(--muted);">Đang suy luận trên GPU...</div></div>';
      const d = await callGen(getParams(document.getElementById('modelSelect').value));
      grid.innerHTML = renderCard(d, 0);
      pushHistory(d.raw_prompt, d.model_short, d.full_text);
    }
  } catch (e) {
    grid.className = 'output-grid';
    grid.innerHTML = `<div class="out-card" style="border-color:#fca5a5;"><div class="out-body" style="color:#b91c1c;">Lỗi: ${escapeHtml(e.message)}</div></div>`;
  } finally {
    setBusy(false);
  }
}

document.getElementById('promptInput').addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    executeRun();
  }
});

function escapeHtml(s) {
  return String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
}
init();
</script>
</body>
</html>
"""


def run_web_server(manager: ModelManager, host: str, port: int, open_browser: bool) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/info":
                self._send_json({
                    "device": str(manager.device),
                    "models": [
                        {
                            "id": m["id"],
                            "label": m["label"],
                            "short": m["short"],
                            "badge": m["badge"],
                            "mode": m["mode"],
                            "tier": m["tier"],
                        }
                        for m in manager.available
                    ],
                    "samples": SAMPLE_PROMPTS,
                    "compare_pairs": available_pairs({m["id"] for m in manager.available}),
                })
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/generate":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                result = manager.infer(
                    model_id=data["model_id"],
                    prompt=data["prompt"],
                    max_new_tokens=int(data.get("max_new_tokens", 100)),
                    temperature=float(data.get("temperature", 0.65)),
                    top_k=int(data["top_k"]) if data.get("top_k") else None,
                    top_p=float(data["top_p"]) if data.get("top_p") else None,
                    repetition_penalty=float(data.get("repetition_penalty", 1.15)),
                    no_repeat_ngram_size=int(data.get("no_repeat_ngram_size", 4)),
                    greedy=bool(data.get("greedy", False)),
                    seed=int(data["seed"]) if data.get("seed") is not None else None,
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print("=" * 60, flush=True)
    print(f"Mini-GPT Demo đang chạy tại: {url}", flush=True)
    print(f"Thiết bị: {manager.device} | Số checkpoint khả dụng: {len(manager.available)}", flush=True)
    for m in manager.available:
        print(f"  - {m['label']}", flush=True)
    print("Nhấn Ctrl + C để dừng server.", flush=True)
    print("=" * 60, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Đã dừng Demo server.")
        server.server_close()


def run_cli(manager: ModelManager) -> None:
    print("Chọn mô hình:")
    for idx, m in enumerate(manager.available, 1):
        print(f"  {idx}. {m['label']}")
    choice = input("Nhập số (mặc định 1): ").strip() or "1"
    spec = manager.available[max(0, min(len(manager.available) - 1, int(choice) - 1))]
    print(f"[*] Đang dùng: {spec['label']} (gõ 'exit' để thoát)")
    while True:
        prompt = input("\nPrompt > ").strip()
        if not prompt or prompt.lower() in ("exit", "quit"):
            break
        res = manager.infer(spec["id"], prompt)
        print(f"\n[{res['new_tokens']} tokens · {res['elapsed_s']}s ({res['tok_per_s']} tok/s)]")
        print(res["full_text"])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Demo Mini-GPT Tiếng Việt (Web UI & CLI)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cli", action="store_true", help="Chạy ở chế độ dòng lệnh thay vì Web UI")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    parser.add_argument("--artifact-root", type=Path, default=ROOT, help="Thư mục chứa runs/ và data/")
    args = parser.parse_args()

    manager = ModelManager(device_str=args.device, artifact_root=args.artifact_root.resolve())
    if args.cli:
        run_cli(manager)
    else:
        run_web_server(manager, args.host, args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
