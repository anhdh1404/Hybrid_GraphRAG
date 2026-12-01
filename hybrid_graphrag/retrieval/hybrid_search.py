#   python -m hybrid_graphrag.retrieval.hybrid_search medical --limit 50
#   python -m hybrid_graphrag.retrieval.hybrid_search novel --source Novel-44557 --limit 50
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from hybrid_graphrag.config import ALPHA, LAMBDA_WEIGHT, QUESTIONS_DIR, QUESTION_FILES, RETRIEVAL_BY_TYPE
from hybrid_graphrag.knowledge_base.embeddings import embed_queries
from hybrid_graphrag.retrieval.graph_search import get_graph_index, graph_search
from hybrid_graphrag.retrieval.vector_search import get_db, vector_search


def _mm(d: dict) -> dict:
    lo, hi = min(d.values()), max(d.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 0.0 for k, v in d.items()}


def hybrid_search(gi, db, question, qvec, top_k, lam=LAMBDA_WEIGHT, alpha=ALPHA, iters=10, pool=3):
    """Gộp điểm: (1-lam)*vector + lam*graph, min-max trên tập ứng viên (top pool*k của mỗi nhánh)."""
    gs = gi.chunk_scores(question, qvec, alpha, iters)
    g_top = sorted(gs, key=gs.get, reverse=True)[:top_k * pool]
    v_top = [c["chunk_id"] for c in db.search(qvec, top_k * pool)]
    cand = list(dict.fromkeys(v_top + g_top))
    v = _mm(db.score(qvec, cand))
    g = _mm({c: gs.get(c, 0.0) for c in cand})
    fin = {c: (1 - lam) * v[c] + lam * g[c] for c in cand}
    best = sorted(fin, key=fin.get, reverse=True)[:top_k]
    return [{**db.get_chunk(c), "hybrid_score": fin[c]} for c in best]


def _text(c: dict) -> str:
    return c.get("text") or c.get("content") or ""


def proxy_recall(chunks, evidence) -> float:
    blob = " ".join(_text(c) for c in chunks).lower()
    ok = 0
    for e in evidence:
        ws = re.findall(r"[a-z0-9]{4,}", e.lower())
        ok += bool(ws) and sum(w in blob for w in ws) / len(ws) >= 0.7
    return ok / max(len(evidence), 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["medical", "novel"])
    ap.add_argument("--source"); ap.add_argument("--limit", type=int)
    ap.add_argument("--lam", type=float, default=LAMBDA_WEIGHT)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()

    qs = json.loads((Path(QUESTIONS_DIR) / QUESTION_FILES[a.domain]).read_text(encoding="utf-8"))
    if a.source:
        qs = [q for q in qs if q.get("source") == a.source]
    if a.limit:
        qs = qs[:a.limit]
    qv = embed_queries([q["question"] for q in qs], show_progress=True)

    res, out = defaultdict(lambda: defaultdict(list)), []
    for q, v in zip(qs, qv):
        src = q["source"] if a.domain == "novel" else None
        db = get_db(a.domain, src)
        gi = get_graph_index(a.domain, src, db)
        t = q["question_type"]; k = RETRIEVAL_BY_TYPE[t]["top_k"]
        r = {"vector": vector_search(db, q["question"], k),
             "graph": graph_search(gi, db, q["question"], v, k, a.alpha, a.iters),
             "hybrid": hybrid_search(gi, db, q["question"], v, k, a.lam, a.alpha, a.iters)}
        for name, chunks in r.items():
            if q.get("evidence"):
                res[t][name].append(proxy_recall(chunks, q["evidence"]))
        out.append({"id": q["id"], "question": q["question"], "question_type": t,
                    **{n: [c["chunk_id"] for c in ch] for n, ch in r.items()}})
    p = Path(f"artifacts/retrieval_{a.domain}{'_' + a.source if a.source else ''}.json")
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'loại câu hỏi':<22}{'n':>4}{'vector':>9}{'graph':>9}{'hybrid':>9}   (proxy recall)")
    for t, d in res.items():
        print(f"{t:<22}{len(d['vector']):>4}" + "".join(f"{np.mean(d[n]):>9.3f}" for n in ("vector", "graph", "hybrid")))
    print(f"Đã lưu id chunk của từng nhánh -> {p}")


if __name__ == "__main__":
    main()