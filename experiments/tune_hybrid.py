# Tune cấu hình hybrid trên tập DEV, chỉ đo Recall@k (không gọi LLM).
#   python -m experiments.tune_hybrid medical --n-dev 100 --alphas 0 0.3 0.5 0.7 1
#   python -m experiments.tune_hybrid novel --dev-sources Novel-25646 Novel-4128 --n-dev 100 --alphas 0 0.3 0.5 0.7 1
# alpha = 0 phải cho đúng R@k của vector (kiểm tra nhanh).
import argparse
import random
import sys
from collections import defaultdict

from experiments.vector_recall import GROUNDED_MIN, KS, evidence_list, toks
from hybrid_graphrag.data.loader import load_questions
from hybrid_graphrag.retrieval.graph_search import retrieve_hybrid
from hybrid_graphrag.retrieval.vector_search import get_db


def gold_sets(q: dict, chunk_toks: list[set], cids: list[str]) -> list[set]:
    """Chunk vàng cho từng evidence grounded (trùng >= GROUNDED_MIN)."""
    out = []
    for ev in evidence_list(q):
        t = toks(ev)
        if not t:
            continue
        ov = [len(t & ct) / len(t) for ct in chunk_toks]
        best = max(ov)
        if best < GROUNDED_MIN:
            continue
        out.append({cids[i] for i, o in enumerate(ov) if o >= best - 1e-9})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["medical", "novel"])
    ap.add_argument("--dev-sources", nargs="*", help="novel: các cuốn dùng làm dev (bắt buộc)")
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--fusion", default="minmax", choices=["minmax", "rrf"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    qs = load_questions(a.domain)
    if a.domain == "novel":
        if not a.dev_sources:
            ap.error("novel cần --dev-sources để tách dev")
        qs = [q for q in qs if q["source"] in set(a.dev_sources)]
    else:
        print("CẢNH BÁO: medical không có tập tách sẵn. Dev lấy từ cùng bộ câu hỏi báo cáo, "
              "cần nêu rõ trong báo cáo hoặc chuyển sang novel làm dev.")

    rng = random.Random(a.seed)
    dev = rng.sample(sorted(qs, key=lambda q: q["id"]), min(a.n_dev, len(qs)))

    cache = {}
    def prep(src):
        if src not in cache:
            db = get_db(a.domain, src)
            cache[src] = ([c["chunk_id"] for c in db.chunks], [toks(c["text"]) for c in db.chunks])
        return cache[src]

    items = []
    for q in dev:
        src = q["source"] if a.domain == "novel" else None
        cids, ctoks = prep(src)
        golds = gold_sets(q, ctoks, cids)
        if golds:
            items.append((q, src, golds))
    n_ev = sum(len(g) for _, _, g in items)
    print(f"dev: {len(items)} câu có evidence đánh giá được, {n_ev} evidence grounded")

    best = None
    for alpha in a.alphas:
        hits = defaultdict(lambda: [0] * len(KS))
        cnt = defaultdict(int)
        for q, src, golds in items:
            ret = retrieve_hybrid(q["question"], a.domain, src, max(KS),
                                  alpha=alpha, pool=a.pool, fusion=a.fusion)
            ids = [c["chunk_id"] for c in ret["chunks"]]
            for g in golds:
                for key in (q["question_type"], "ALL"):
                    cnt[key] += 1
                    for j, k in enumerate(KS):
                        hits[key][j] += bool(g & set(ids[:k]))

        print(f"\nalpha={alpha}  fusion={a.fusion}  pool={a.pool}")
        print(f"{'type':<22}{'grounded':>10}" + "".join(f"{'R@' + str(k):>8}" for k in KS))
        for key in sorted(cnt, key=lambda x: (x == "ALL", x)):
            print(f"{key:<22}{cnt[key]:>10}" + "".join(f"{hits[key][j] / cnt[key]:>8.3f}" for j in range(len(KS))))

        r20 = hits["ALL"][-1] / cnt["ALL"]
        if best is None or r20 > best[1]:
            best = (alpha, r20)

    print(f"\nCấu hình tốt nhất trên dev (theo ALL R@{KS[-1]}): alpha={best[0]} ({best[1]:.3f})")
    print("Khóa cấu hình này trước khi chạy tập đánh giá; không chỉnh lại sau khi xem kết quả test.")


if __name__ == "__main__":
    main()