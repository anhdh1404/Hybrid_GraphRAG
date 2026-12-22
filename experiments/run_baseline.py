# Sinh câu trả lời cho mẫu phân tầng, song song theo --workers; ghi JSONL, chạy lại sẽ bỏ qua câu đã làm.
# Câu nào lỗi sẽ không được ghi, nên chạy lại sẽ thử lại đúng câu đó.
#   python -m experiments.run_baseline medical --n-per-type 3 --mode vector --top-k 20 --tag qwen_vector_small --workers 8
#   python -m experiments.run_baseline medical --n-per-type 0 --mode vector --top-k 20 --tag qwen_vector --workers 16
#   python -m experiments.run_baseline medical --n-per-type 0 --mode graph  --top-k 20 --tag qwen_graph  --workers 16
#   python -m experiments.run_baseline novel --mode hybrid --alpha 0.5 --dev-ids experiments/dev_ids.json --n-per-type 0 --tag dev_a05 --workers 16
#   python -m experiments.run_baseline novel --mode hybrid_mmr --alpha 0.5 --mmr-lambda 0.7 --dev-ids experiments/dev_ids.json --n-per-type 0 --tag dev_mmr7 --workers 16
#   --n-per-type 0 = toàn bộ câu hỏi; --top-k 20 để thử top_k khác (tên file tự thêm hậu tố _k20)
import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from hybrid_graphrag.config import ARTIFACTS_DIR
from hybrid_graphrag.data.loader import load_questions
from hybrid_graphrag.generation.vllm_client import VLLMServerError
from hybrid_graphrag.knowledge_base.embeddings import embed_query
from hybrid_graphrag.main import RETRIEVERS, answer_question


def stratified(questions: list[dict], n: int, seed: int = 42) -> list[dict]:
    """n câu mỗi loại; cố định theo seed + id nên các hệ thống khác nhau được chấm trên cùng tập câu."""
    if n <= 0:
        return sorted(questions, key=lambda q: q["id"])
    by_type = defaultdict(list)
    for q in sorted(questions, key=lambda q: q["id"]):
        by_type[q["question_type"]].append(q)
    rng = random.Random(seed)
    out = []
    for t in sorted(by_type):
        out += rng.sample(by_type[t], min(n, len(by_type[t])))
    return out


def read_done(path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["medical", "novel"])
    ap.add_argument("--sources", nargs="*", help="novel: chỉ lấy các cuốn này (mặc định: cả 20)")
    ap.add_argument("--dev-ids", help="file json chứa danh sách id câu hỏi cần chạy (ví dụ experiments/dev_ids.json)")
    ap.add_argument("--n-per-type", type=int, default=20)
    ap.add_argument("--mode", default="vector", choices=list(RETRIEVERS))
    ap.add_argument("--alpha", type=float, default=None, help="trọng số PPR cho mode hybrid (mặc định: ALPHA_HYBRID)")
    ap.add_argument("--mmr-lambda", type=float, default=None,
                    help="λ của MMR cho mode hybrid_mmr (mặc định: MMR_LAMBDA)")
    ap.add_argument("--top-k", type=int, help="ghi đè top_k theo loại câu hỏi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16, help="số yêu cầu song song tới vLLM")
    ap.add_argument("--tag", help="tên lượt chạy (mặc định: baseline_<mode>[_k<top_k>])")
    a = ap.parse_args()

    tag = a.tag or f"baseline_{a.mode}" + (f"_k{a.top_k}" if a.top_k else "")
    out_path = ARTIFACTS_DIR / "runs" / f"{tag}_{a.domain}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    qs = load_questions(a.domain)
    if a.sources:
        qs = [q for q in qs if q["source"] in set(a.sources)]
    if a.dev_ids:
        with open(a.dev_ids, encoding="utf-8") as f:
            keep = set(json.load(f))
        qs = [q for q in qs if q["id"] in keep]
        print(f"lọc theo {a.dev_ids}: còn {len(qs)} câu")
    sample = stratified(qs, a.n_per_type, a.seed)
    done = read_done(out_path)
    todo = [q for q in sample if q["id"] not in done]
    print(f"[{tag}] mẫu {len(sample)} câu, đã xong {len(sample) - len(todo)}, còn {len(todo)}, workers={a.workers}")
    if not todo:
        print(f"Đã lưu: {out_path}")
        return

    # Nạp mô hình embedding một lần trước khi mở các luồng
    embed_query("warmup")

    def work(q: dict):
        src = q["source"] if a.domain == "novel" else None
        return q, answer_question(q["question"], a.domain, src, q["question_type"], a.top_k,
                                  mode=a.mode, alpha=a.alpha, mmr_lambda=a.mmr_lambda)

    skipped = 0
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, q) for q in todo]
        try:
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    q, r = fut.result()
                except VLLMServerError:
                    raise  # server chết: dừng hẳn
                except Exception as e:  # lỗi riêng của câu này: bỏ qua, lần sau thử lại
                    skipped += 1
                    print(f"  [bỏ qua] {type(e).__name__}: {str(e)[:150]}")
                    continue
                rec = {
                    "id": q["id"], "domain": a.domain, "source": q["source"],
                    "question_type": q["question_type"], "question": q["question"],
                    "gold_answer": q["answer"], "mode": a.mode,
                    "alpha": a.alpha, "mmr_lambda": a.mmr_lambda,
                    "answer": r["answer"], "retrieved": [c["chunk_id"] for c in r["chunks"]],
                    "facts": r["facts"], "top_k": r["top_k"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}")
        except (VLLMServerError, KeyboardInterrupt) as e:
            ex.shutdown(wait=False, cancel_futures=True)
            print(f"\n[run] DỪNG: {e!r}\n[run] Kết quả đã lưu, chạy lại cùng lệnh để tiếp tục.")

    if skipped:
        print(f"[run] {skipped} câu bị bỏ qua, chạy lại cùng lệnh để thử lại.")
    print(f"Đã lưu: {out_path}")


if __name__ == "__main__":
    main()