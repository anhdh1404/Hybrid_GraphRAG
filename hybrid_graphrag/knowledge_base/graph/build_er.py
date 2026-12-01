# ER giai đoạn A (linking) trên g3_graph: giữ nguyên node, thêm cạnh synonym giữa canonical và alias.
#   python -m hybrid_graphrag.knowledge_base.graph.build_er medical --sweep
#   python -m hybrid_graphrag.knowledge_base.graph.build_er novel --source Novel-8559 --sweep
#   python -m hybrid_graphrag.knowledge_base.graph.build_er novel --source Novel-8559
#   python -m hybrid_graphrag.knowledge_base.graph.build_er novel --source Novel-8559 --llm --workers 16
#   python -m hybrid_graphrag.knowledge_base.graph.build_er novel --llm --workers 16      (cả 20 cuốn)
import argparse
import glob
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from hybrid_graphrag.config import index_dir
from hybrid_graphrag.data.loader import load_corpus
from hybrid_graphrag.generation.vllm_client import (
    VLLMOutputError, VLLMServerError, call_vllm_json, get_vllm_usage, vllm_server_ready,
)
from hybrid_graphrag.knowledge_base.embeddings import embed_texts

MIN_DEGREE = 2
MAX_UNITS_CTX = 5
AUTO_MERGE = 0.93            # nâng từ 0.90: tránh gộp nhầm "... SUPPLEMENT" với bản không có
GRAY_LOW = 0.70
MIN_NAME_SIM_AUTO = 0.5      # dưới mức này không được auto-merge, dù cosine cao
MAX_CLUSTER_FRAC = 0.5       # cụm vẫn lớn hơn mức này sau khi chia đệ quy thì bỏ qua
MAX_KMEANS_N = 3000
MAX_CONSECUTIVE_ERRORS = 20
MAX_SPLIT_DEPTH = 3
CONFLICT_SAMPLE = 20         # số cặp bị conflict in ra để kiểm tra
CACHE_DIR = Path("artifacts/cache/er")

TITLE_RE = re.compile(r"^(mr|mrs|ms|miss|dr|prof|sir|lady|lord|the|a|an)\.?\s+", re.I)
STOP = {"of", "the", "an", "and", "in", "from", "with", "for", "at", "to", "on"}  # "a" bỏ khỏi STOP: thường là ký hiệu (COCK A)
OPPOSITES = [{"male", "female"}, {"up", "down"}, {"upper", "lower"}, {"before", "after"},
             {"left", "right"}, {"inner", "outer"}, {"positive", "negative"}]


class TooManyErrors(RuntimeError):
    """Nhiều cặp lỗi liên tiếp: nghi lỗi cấu hình (prompt, schema), dừng để kiểm tra."""


class SameVerdict(BaseModel):
    same: bool
    reason: str


# ---------- chuẩn hóa tên ----------
def raw_tokens(s: str) -> set[str]:
    """Token có giữ dấu nháy: S và S' là hai đối tượng khác nhau."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    for _ in range(2):
        s = TITLE_RE.sub("", s)
    return set(re.findall(r"[a-z0-9]+'*", s))


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def name_sim(ta: set[str], tb: set[str]) -> float:
    """Jaccard trên token đã bỏ số nhiều và từ dừng. Không dùng substring."""
    a = {_stem(t) for t in ta - STOP}
    b = {_stem(t) for t in tb - STOP}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def conflict(ta: set[str], tb: set[str]) -> bool:
    """Chặn khi khác biệt nằm ở ký hiệu (dấu nháy, hoặc chữ cái đơn ở cả hai bên nhưng khác nhau)
    hoặc đối nghĩa. Không chặn khi chỉ khác từ thường hoặc khác số đếm."""
    if any(t.endswith("'") for t in (ta ^ tb) - STOP):   # S' khác S
        return True
    sym_a = {t for t in ta - STOP if len(t.rstrip("'")) == 1}
    sym_b = {t for t in tb - STOP if len(t.rstrip("'")) == 1}
    if sym_a and sym_b and sym_a != sym_b:              # WIRE A / WIRE B
        return True
    for pair in OPPOSITES:
        x, y = ta & pair, tb & pair
        if x and y and x != y:
            return True
    return False


# ---------- nạp đồ thị ----------
def load_g3(base: Path, suffix: str):
    fs = sorted(glob.glob(str(base / f"g3_graph_*-{suffix}.gml")))
    if not fs:
        raise FileNotFoundError(f"Không có g3_graph_*-{suffix}.gml trong {base}")
    p = Path(fs[0])
    return nx.read_gml(str(p)), p.stem.removeprefix("g3_graph_")


def entity_degree(g: nx.Graph, n: str) -> int:
    return sum(1 for _, _, d in g.edges(n, data=True) if d.get("kind") in ("mentions", "relation"))


def entity_community(g: nx.Graph, n: str) -> int:
    c = Counter(g.nodes[u].get("community", -1) for u in g.neighbors(n)
                if g.nodes[u].get("kind") == "unit" and g.edges[n, u].get("kind") == "mentions")
    c.pop(-1, None)
    return c.most_common(1)[0][0] if c else -1


# ---------- ngữ cảnh và vector ----------
def context_text(g: nx.Graph, n: str) -> str:
    rels = [g.nodes[v].get("name", v[2:]) for _, v, d in g.edges(n, data=True) if d.get("kind") == "relation"]
    units = [g.nodes[u]["text"] for u in g.neighbors(n)
             if g.nodes[u].get("kind") == "unit" and g.edges[n, u].get("kind") == "mentions" and g.nodes[u].get("text")]
    return f"{g.nodes[n]['name']}. Quan hệ với: {', '.join(sorted(set(rels))[:10])}. " + " ".join(units[:MAX_UNITS_CTX])


def build_vectors(g: nx.Graph, ents: list[str]) -> np.ndarray:
    ctx = np.asarray(embed_texts([context_text(g, n) for n in ents], show_progress=False), dtype="float32")
    nm = np.asarray(embed_texts([g.nodes[n]["name"] for n in ents], show_progress=False), dtype="float32")
    v = ctx + 0.5 * nm
    faiss.normalize_L2(v)
    return v


# ---------- blocking ----------
def choose_k(vecs: np.ndarray) -> int:
    n = len(vecs)
    base = max(2, round(n / 10))
    if n > MAX_KMEANS_N:
        return base
    best_k, best_s = None, -1.0
    for k in sorted({max(2, base + d) for d in (-base // 2, 0, base // 2)}):
        if k >= n:
            continue
        labels = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(vecs)
        if len(set(labels)) < 2:
            continue
        s = silhouette_score(vecs, labels, metric="cosine")
        if s > best_s:
            best_k, best_s = k, s
    return best_k or 1


def split_group(vecs: np.ndarray, members: list[int], depth: int = 0) -> list[list[int]]:
    """Chia đệ quy một nhóm quá lớn bằng k-means với k lớn hơn. members là chỉ số toàn cục (vào ents/vecs)."""
    if len(members) < 2:
        return []
    if len(members) <= 10 or depth >= MAX_SPLIT_DEPTH:
        return [members]
    k = min(len(members) - 1, max(2, len(members) // 5))
    labels = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(vecs[members])
    groups = defaultdict(list)
    for i, l in zip(members, labels):
        groups[l].append(i)
    out = []
    for grp in groups.values():
        if len(grp) > MAX_CLUSTER_FRAC * len(members):
            out.extend(split_group(vecs, grp, depth + 1))
        elif len(grp) >= 2:
            out.append(grp)
    return out


def block(g: nx.Graph, ents: list[str], vecs: np.ndarray) -> list[list[int]]:
    by_comm = defaultdict(list)
    for i, n in enumerate(ents):
        by_comm[entity_community(g, n)].append(i)
    blocks = []
    for c, idx in by_comm.items():
        if len(idx) < 2:
            continue
        k = choose_k(vecs[idx])
        if k <= 1:
            blocks.append(idx)
            continue
        labels = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(vecs[idx])
        groups = defaultdict(list)
        for i, l in zip(idx, labels):   # i là chỉ số toàn cục
            groups[l].append(i)
        for grp in groups.values():
            if len(grp) > MAX_CLUSTER_FRAC * len(idx):
                blocks.extend(split_group(vecs, grp))
            elif len(grp) >= 2:
                blocks.append(grp)
    return blocks


# ---------- quyết định gộp ----------
def score_pair(g, a: str, b: str, va: np.ndarray, vb: np.ndarray) -> float:
    ta, tb = raw_tokens(g.nodes[a]["name"]), raw_tokens(g.nodes[b]["name"])
    cos = float(va @ vb)
    ns = name_sim(ta, tb)
    s = 0.6 * cos + 0.4 * ns
    if ns < MIN_NAME_SIM_AUTO and s >= AUTO_MERGE:
        s = AUTO_MERGE - 1e-6         # cosine cao nhưng tên lệch: hạ xuống vùng xám, không auto
    return s


def _cache_path(a_name: str, b_name: str, ctx_a: str, ctx_b: str) -> Path:
    key = hashlib.sha256(json.dumps([a_name, b_name, ctx_a, ctx_b], ensure_ascii=False).encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


def llm_same(g, a: str, b: str) -> bool:
    """VLLMOutputError (lỗi riêng cặp này) và VLLMServerError (server) đều lan lên để caller xử lý."""
    na, nb = g.nodes[a]["name"], g.nodes[b]["name"]
    ca, cb = context_text(g, a)[:600], context_text(g, b)[:600]
    cp = _cache_path(na, nb, ca, cb)
    if cp.exists():
        return bool(json.loads(cp.read_text(encoding="utf-8"))["same"])

    system = ("Bạn là chuyên gia gộp thực thể trong đồ thị tri thức. Chỉ trả lời bằng JSON hợp lệ, "
              "không có văn bản khác, không có khối markdown.")
    user = (f"Hai thực thể sau có phải cùng một đối tượng không? Lưu ý: tên khác nhau ở số, "
            f"chữ cái đơn, dấu nháy (') hoặc đối nghĩa (male/female) thì là hai đối tượng khác nhau.\n"
            f"A: {na}\nB: {nb}\nNgữ cảnh A: {ca}\nNgữ cảnh B: {cb}\n"
            f'Trả về: {{"same": true|false, "reason": "..."}}')
    out = call_vllm_json(user, system, SameVerdict, max_output_tokens=200)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return bool(out["same"])


def decide_pairs(g, ents, vecs, blocks, use_llm: bool, workers: int, show_conflicts: bool = False):
    pairs, stats = [], Counter()
    gray, conflicted = [], []
    for blk in blocks:
        for x in range(len(blk)):
            for y in range(x + 1, len(blk)):
                i, j = blk[x], blk[y]
                a, b = ents[i], ents[j]
                ta, tb = raw_tokens(g.nodes[a]["name"]), raw_tokens(g.nodes[b]["name"])
                if conflict(ta, tb):
                    stats["loại_conflict"] += 1
                    conflicted.append((g.nodes[a]["name"], g.nodes[b]["name"]))
                    continue
                s = score_pair(g, a, b, vecs[i], vecs[j])
                if s >= AUTO_MERGE:
                    pairs.append((a, b, s, "auto"))
                    stats["auto"] += 1
                elif s >= GRAY_LOW:
                    gray.append((a, b, s))
                else:
                    stats["loại_điểm"] += 1
    stats["xám"] = len(gray)

    if show_conflicts and conflicted:
        print(f"  [conflict] {len(conflicted)} cặp bị chặn, mẫu ngẫu nhiên {min(CONFLICT_SAMPLE, len(conflicted))}:")
        for na, nb in random.sample(conflicted, min(CONFLICT_SAMPLE, len(conflicted))):
            print(f"     - {na!r}  <->  {nb!r}")

    if not use_llm:
        stats["xám_bỏ"] = len(gray)
        return pairs, stats

    consec = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(llm_same, g, a, b): (a, b, s) for a, b, s in gray}
        try:
            for n, fut in enumerate(as_completed(futs), 1):
                a, b, s = futs[fut]
                try:
                    same = fut.result()
                except VLLMOutputError as e:
                    stats["llm_lỗi"] += 1
                    consec += 1
                    print(f"  [bỏ qua] {g.nodes[a]['name']} / {g.nodes[b]['name']}: {str(e)[:150]}")
                    if consec >= MAX_CONSECUTIVE_ERRORS:
                        raise TooManyErrors(f"{MAX_CONSECUTIVE_ERRORS} cặp lỗi liên tiếp")
                    continue
                consec = 0
                if same:
                    pairs.append((a, b, s, "llm"))
                    stats["llm_yes"] += 1
                else:
                    stats["llm_no"] += 1
                if n % 200 == 0 or n == len(futs):
                    print(f"  LLM {n}/{len(futs)}")
        except BaseException:
            # dừng sạch khi lỗi server, lỗi liên tiếp hoặc Ctrl+C; cache đã lưu từng cặp
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    return pairs, stats


# ---------- union-find, canonical ----------
def cluster_pairs(g, pairs):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        canon = max(members, key=lambda n: (entity_degree(g, n), len(g.nodes[n]["name"])))
        out.append((canon, [m for m in members if m != canon]))
    return out


# ---------- ghi kết quả ----------
def apply_linking(g: nx.Graph, groups) -> nx.Graph:
    g2 = g.copy()
    for canon, aliases in groups:
        g2.nodes[canon]["aliases"] = " | ".join(sorted(g.nodes[x]["name"] for x in aliases))
        for al in aliases:
            g2.add_edge(canon, al, kind="synonym", weight=1.0)
    return g2


def process(domain: str, source: str | None, a) -> None:
    base = index_dir(domain, source if domain == "novel" else None)
    g, tag = load_g3(base, a.suffix)
    ents = [n for n, d in g.nodes(data=True)
            if d.get("kind") == "entity" and entity_degree(g, n) >= MIN_DEGREE]
    print(f"\n===== {source or domain} | {tag} =====")
    print(f"Entity: {sum(1 for _, d in g.nodes(data=True) if d.get('kind') == 'entity')}, bậc >= {MIN_DEGREE}: {len(ents)}")
    if len(ents) < 2:
        return

    vecs = build_vectors(g, ents)
    blocks = block(g, ents, vecs)
    sizes = [len(b) for b in blocks]
    print(f"Blocking: {len(blocks)} khối, kích thước TB {np.mean(sizes) if sizes else 0:.1f}, max {max(sizes, default=0)}")

    if a.sweep:
        _, stats = decide_pairs(g, ents, vecs, blocks, use_llm=False, workers=1, show_conflicts=True)
        print(f"  Quyết định: {dict(stats)}")
        return

    pairs, stats = decide_pairs(g, ents, vecs, blocks, use_llm=a.llm, workers=a.workers)
    groups = cluster_pairs(g, pairs)
    print(f"Quyết định: {dict(stats)}; {len(groups)} nhóm, {sum(len(x) for _, x in groups)} alias")

    emap = {g.nodes[al]["name"]: g.nodes[canon]["name"] for canon, aliases in groups for al in aliases}
    (base / f"er_map_{tag}.json").write_text(json.dumps({"entities": emap}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(base / f"er_merges_{tag}.jsonl", "w", encoding="utf-8") as f:
        for a_, b_, s, how in pairs:
            f.write(json.dumps({"a": g.nodes[a_]["name"], "b": g.nodes[b_]["name"],
                                "score": round(s, 4), "how": how}, ensure_ascii=False) + "\n")

    g2 = apply_linking(g, groups)
    out = base / f"g3_graph_{tag}-er.gml"
    nx.write_gml(g2, str(out))
    print(f"[er] đã lưu {out.name}, er_map_{tag}.json, er_merges_{tag}.jsonl")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["medical", "novel"])
    ap.add_argument("--source")
    ap.add_argument("--suffix", default="full")
    ap.add_argument("--llm", action="store_true", help="gửi vùng xám cho Qwen")
    ap.add_argument("--workers", type=int, default=16, help="số luồng gọi vLLM (khi --llm)")
    ap.add_argument("--sweep", action="store_true", help="chỉ in thống kê, không ghi")
    a = ap.parse_args()
    if a.llm and not vllm_server_ready():
        sys.exit("Không thấy server vLLM. Khởi động server trước, hoặc bỏ --llm.")
    targets = [None] if a.domain == "medical" else (
        [a.source] if a.source else [d["corpus_name"] for d in load_corpus("novel")])
    try:
        for s in targets:
            process(a.domain, s, a)
    except (VLLMServerError, TooManyErrors) as e:
        sys.exit(f"\n[er] DỪNG: {e}\n[er] Cache đã lưu, chạy lại cùng lệnh để tiếp tục.")
    except KeyboardInterrupt:
        sys.exit("\n[er] Ngắt tay. Chạy lại để tiếp tục từ cache.")
    if a.llm:
        u = get_vllm_usage()
        print(f"\n[er] token vLLM: {u['calls']} lượt, {u['prompt_tokens']:,} vào, {u['output_tokens']:,} ra")


if __name__ == "__main__":
    main()