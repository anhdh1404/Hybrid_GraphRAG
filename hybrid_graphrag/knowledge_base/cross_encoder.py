# Cross-encoder reranker (BAAI/bge-reranker-v2-m3): chấm điểm cặp (câu hỏi, chunk).
# Khác bi-encoder (embeddings.py): đọc câu hỏi và chunk cùng lúc, chính xác hơn nhưng chậm hơn.
import os
import threading

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_MAX_LEN = 512
RERANK_BATCH = 16  # số cặp mỗi lần đưa vào mô hình, giảm nếu thiếu VRAM

_lock = threading.Lock()
_model = None


def get_reranker():
    """Nạp mô hình đúng một lần, an toàn khi nhiều luồng gọi.
    Dùng GPU fp16 nếu có; đặt RERANK_DEVICE=cpu để ép chạy CPU."""
    global _model
    with _lock:
        if _model is None:
            device = os.environ.get("RERANK_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                RERANK_MODEL, torch_dtype=dtype).to(device).eval()
            _model = {"model": mdl, "tokenizer": tok, "device": device}
            print(f"[rerank] {RERANK_MODEL} on {device} ({dtype})")
    return _model


def rerank_scores(query: str, texts: list[str]) -> np.ndarray:
    """Điểm cross-encoder cho từng cặp (query, text), cùng thứ tự với texts."""
    if not texts:
        return np.zeros(0, dtype="float32")
    m = get_reranker()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), RERANK_BATCH):
            pairs = [[query, t] for t in texts[s:s + RERANK_BATCH]]
            inp = m["tokenizer"](pairs, padding=True, truncation=True,
                                 max_length=RERANK_MAX_LEN, return_tensors="pt").to(m["device"])
            logits = m["model"](**inp, return_dict=True).logits.view(-1).float()
            out.append(logits.cpu().numpy())
    return np.concatenate(out)