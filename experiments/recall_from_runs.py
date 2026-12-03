#   python -m experiments.recall_from_runs artifacts/runs/qwen_vector_medical.jsonl artifacts/runs/qwen_graph_medical.jsonl
import json
import sys
from collections import defaultdict

from experiments.vector_recall import GROUNDED_MIN, KS, evidence_list, toks
from hybrid_graphrag.data.loader import load_questions
from hybrid_graphrag.retrieval.vector_search import get_db


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    db = get_db("medical")
    cids = [c["chunk_id"] for c in db.chunks]
    chunk_toks = [toks(c["text"]) for c in db.chunks]
    qmap = {q["id"]: q for q in load_questions("medical")}

    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        rows = defaultdict(lambda: {"ev": 0, "grounded": 0, **{k: 0 for k in KS}})
        short = 0
        for rec in recs:
            q = qmap[rec["id"]]
            ret = rec["retrieved"]
            short += len(ret) < max(KS)
            for ev in evidence_list(q):
                t = toks(ev)
                if not t:
                    continue
                ov = [len(t & ct) / len(t) for ct in chunk_toks]
                best = max(ov)
                gold = {cids[i] for i, o in enumerate(ov) if o >= best - 1e-9}
                for key in (q["question_type"], "ALL"):
                    r = rows[key]
                    r["ev"] += 1
                    if best < GROUNDED_MIN:
                        continue
                    r["grounded"] += 1
                    for k in KS:
                        r[k] += bool(gold & set(ret[:k]))

        print(f"\n{path}  ({len(recs)} câu, {short} câu có retrieved < {max(KS)} chunk)")
        print(f"{'type':<22}{'evid':>6}{'grounded':>10}" + "".join(f"{'R@' + str(k):>8}" for k in KS))
        for key in sorted(rows, key=lambda x: (x == "ALL", x)):
            r = rows[key]
            g = max(r["grounded"], 1)
            print(f"{key:<22}{r['ev']:>6}{r['grounded']:>10}" + "".join(f"{r[k] / g:>8.3f}" for k in KS))


if __name__ == "__main__":
    main()