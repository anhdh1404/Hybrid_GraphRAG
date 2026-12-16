# Xuất danh sách id dev, cùng thứ tự lấy mẫu và lọc với tune_hybrid. Khử trùng id.
#   python -m experiments.export_dev_ids --dev-sources Novel-25646 Novel-4128 --n-dev 100 --seed 1
import argparse
import json
import random

from experiments.vector_recall import GROUNDED_MIN, evidence_list, toks
from hybrid_graphrag.data.loader import load_questions
from hybrid_graphrag.retrieval.vector_search import get_db

ap = argparse.ArgumentParser()
ap.add_argument("--dev-sources", nargs="+", required=True)
ap.add_argument("--n-dev", type=int, default=100)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="experiments/dev_ids.json")
a = ap.parse_args()

qs = [q for q in load_questions("novel") if q["source"] in set(a.dev_sources)]
print(f"số câu sau khi lọc source: {len(qs)}, id duy nhất: {len({q['id'] for q in qs})}")

seen, uniq = set(), []
for q in qs:
    if q["id"] not in seen:
        seen.add(q["id"])
        uniq.append(q)
qs = uniq

rng = random.Random(a.seed)
dev = rng.sample(sorted(qs, key=lambda q: q["id"]), min(a.n_dev, len(qs)))

keep = []
for q in dev:
    db = get_db("novel", q["source"])
    chunk_toks = [toks(c["text"]) for c in db.chunks]
    ok = False
    for ev in evidence_list(q):
        t = toks(ev)
        if t and max(len(t & ct) / len(t) for ct in chunk_toks) >= GROUNDED_MIN:
            ok = True
            break
    if ok:
        keep.append(q["id"])

json.dump(keep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"đã ghi {len(keep)} id vào {a.out}")