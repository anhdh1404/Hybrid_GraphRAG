# Recall@k tính từ file run_baseline, đọc đúng domain và source của từng bản ghi.
#   python -m experiments.recall_from_runs artifacts/runs/qwen_vector_medical.jsonl
#   python -m experiments.recall_from_runs artifacts/runs/qwen_vector_novel.jsonl
import json
import sys
from collections import defaultdict

from experiments.vector_recall import GROUNDED_MIN, KS, evidence_list, toks
from hybrid_graphrag.data.loader import load_questions
from hybrid_graphrag.retrieval.vector_search import get_db


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    dbs, qmaps = {}, {}
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        domain = recs[0].get("domain", "medical")
        rows = defaultdict(lambda: {"ev": 0, "grounded": 0, **{k: 0 for k in KS}})
        short = 0
        for rec in recs:
            src = rec["source"] if domain == "novel" else None
            key = (domain, src)
            if key not in dbs:
                dbs[key] = get_db(domain, src)
                qmaps[key] = {q["id"]: q for q in load_questions(domain, source=src)}
            db = dbs[key]
            cids = [c["chunk_id"] for c in db.chunks]
            chunk_toks = [toks(c["text"]) for c in db.chunks]
            q = qmaps[key][rec["id"]]
            ret = rec["retrieved"]
            short += len(ret) < max(KS)
            for ev in evidence_list(q):
                t = toks(ev)
                if not t:
                    continue
                ov = [len(t & ct) / len(t) for ct in chunk_toks]
                best = max(ov)
                gold = {cids[i] for i, o in enumerate(ov) if o >= best - 1e-9}
                for k2 in (q["question_type"], "ALL"):
                    r = rows[k2]
                    r["ev"] += 1
                    if best < GROUNDED_MIN:
                        continue
                    r["grounded"] += 1
                    for k in KS:
                        r[k] += bool(gold & set(ret[:k]))
        print(f"\n{path}  ({len(recs)} câu, {short} câu có retrieved < {max(KS)} chunk)")
        print(f"{'type':<22}{'evid':>6}{'grounded':>10}{'ratio':>8}" + "".join(f"{'R@' + str(k):>8}" for k in KS))
        for key2 in sorted(rows, key=lambda x: (x == "ALL", x)):
            r = rows[key2]
            g = max(r["grounded"], 1)
            print(f"{key2:<22}{r['ev']:>6}{r['grounded']:>10}{r['grounded'] / r['ev']:>8.2f}"
                  + "".join(f"{r[k] / g:>8.3f}" for k in KS))


if __name__ == "__main__":
    main()