# Truy xuất graph và hybrid. Graph: PPR trên G3, điểm chunk = PPR mass tới chunk.
# Hybrid: lấy pool chunk ứng viên theo vector, trộn điểm vector với điểm PPR (min-max hoặc RRF).
import glob
import json
import math
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np

from hybrid_graphrag.config import index_dir
from hybrid_graphrag.knowledge_base.embeddings import embed_query
from hybrid_graphrag.retrieval.vector_search import get_db

SEEDS = 10          # số unit/H làm điểm xuất phát
SEED_TEMP = 0.05    # softmax trên cosine của seed
ALPHA = 0.85        # PPR: xác suất đi theo cạnh (restart = 0.15)
FACTS = 10          # số unit đưa vào facts
COMM_FACTS = 3      # số tóm tắt community đưa vào facts

HYBRID_POOL = 50        # số chunk ứng viên lấy từ vector
ALPHA_HYBRID = 0.5      # trọng số PPR trong điểm trộn; (1 - ALPHA_HYBRID) là trọng số vector
FUSION = "minmax"       # "minmax" hoặc "rrf"
RRF_K = 60


@lru_cache(maxsize=24)
def load_g3(domain: str, source: str | None):
    base = index_dir(domain, source if domain == "novel" else None)
    gfs = sorted(glob.glob(str(base / "g3_graph_*-full.gml")))
    if not gfs:
        raise FileNotFoundError(f"Không có g3_graph_*-full.gml trong {base}. Chạy build_g3 trước.")
    gpath = Path(gfs[0])
    tag = gpath.stem.removeprefix("g3_graph_")
    g = nx.read_gml(str(gpath))
    emb = np.load(base / f"g3_embeddings_{tag}.npy").astype("float32")
    ids = json.loads((base / f"g3_nodes_{tag}.json").read_text(encoding="utf-8"))
    if len(ids) != len(emb):
        raise ValueError(f"g3_nodes ({len(ids)}) và g3_embeddings ({len(emb)}) không khớp")

    # Trọng số PPR: weight chia theo log(1 + bậc) của entity hub
    deg = dict(g.degree())
    pg = nx.Graph()
    pg.add_nodes_from(g.nodes())
    for a, b, d in g.edges(data=True):
        hub = 1.0
        for x in (a, b):
            if g.nodes[x].get("kind") == "entity":
                hub = max(hub, math.log(1 + deg[x]))
        pg.add_edge(a, b, w=float(d.get("weight", 1.0)) / hub)

    chunk_nodes = [n for n, d in g.nodes(data=True) if d.get("kind") == "chunk"]
    cid2node = {g.nodes[n]["chunk_id"]: n for n in chunk_nodes}
    return g, pg, ids, emb, chunk_nodes, cid2node


def _query_vec(question: str) -> np.ndarray:
    return np.asarray(embed_query(question), dtype="float32").reshape(-1)


def _ppr(q: np.ndarray, g, pg, ids, emb) -> dict:
    """PageRank cá nhân hóa, seed = SEEDS node gần câu hỏi nhất theo cosine."""
    sims = emb @ q
    m = min(SEEDS, len(sims))
    top = np.argpartition(-sims, m - 1)[:m]
    top = top[np.argsort(-sims[top])]
    w = np.exp((sims[top] - sims[top].max()) / SEED_TEMP)
    w = w / w.sum()
    pers = {ids[i]: float(x) for i, x in zip(top, w)}
    return nx.pagerank(pg, alpha=ALPHA, personalization=pers, weight="w")


def _facts(g, pr: dict) -> list[str]:
    units = sorted((n for n in pr if g.nodes[n].get("kind") == "unit"), key=pr.get, reverse=True)[:FACTS]
    comms = sorted(
        (n for n in pr if g.nodes[n].get("kind") == "community" and g.nodes[n].get("description")),
        key=pr.get, reverse=True)[:COMM_FACTS]
    return [g.nodes[n]["text"] for n in units] + [f"[Chủ đề] {g.nodes[n]['description']}" for n in comms]


def retrieve_graph(question: str, domain: str, source: str | None, top_k: int, **_) -> dict:
    g, pg, ids, emb, chunk_nodes, _ = load_g3(domain, source)
    pr = _ppr(_query_vec(question), g, pg, ids, emb)
    db = get_db(domain, source)
    ranked = sorted(chunk_nodes, key=lambda n: pr.get(n, 0.0), reverse=True)[:top_k]
    chunks = [{**db.get_chunk(g.nodes[n]["chunk_id"]), "score": float(pr.get(n, 0.0))} for n in ranked]
    return {"chunks": chunks, "facts": _facts(g, pr)}


def _minmax(x: np.ndarray) -> np.ndarray:
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-12 else np.zeros_like(x)


def _rank_desc(x: np.ndarray) -> np.ndarray:
    """Hạng 1-based, lớn nhất là hạng 1."""
    return np.argsort(np.argsort(-x)) + 1


def retrieve_hybrid(
    question: str,
    domain: str,
    source: str | None,
    top_k: int,
    alpha: float | None = None,
    pool: int | None = None,
    fusion: str | None = None,
) -> dict:
    """Trộn điểm vector và điểm PPR trên cùng pool ứng viên.
    alpha = 0 cho đúng thứ hạng vector (trong pool); alpha = 1 chỉ dùng PPR."""
    alpha = ALPHA_HYBRID if alpha is None else alpha
    pool = HYBRID_POOL if pool is None else pool
    fusion = FUSION if fusion is None else fusion

    g, pg, ids, emb, _, cid2node = load_g3(domain, source)
    db = get_db(domain, source)
    q = _query_vec(question)
    pr = _ppr(q, g, pg, ids, emb)

    cands = db.search(q, max(pool, top_k))  # [{**chunk, vector_score}, ...] giảm dần
    vec = np.array([c["vector_score"] for c in cands], dtype="float64")
    ppr = np.array([pr.get(cid2node[c["chunk_id"]], 0.0) if c["chunk_id"] in cid2node else 0.0
                    for c in cands], dtype="float64")

    if fusion == "rrf":
        score = alpha / (RRF_K + _rank_desc(ppr)) + (1 - alpha) / (RRF_K + _rank_desc(vec))
    elif fusion == "minmax":
        score = alpha * _minmax(ppr) + (1 - alpha) * _minmax(vec)
    else:
        raise ValueError(f"fusion '{fusion}' không hợp lệ (minmax | rrf)")

    order = np.argsort(-score, kind="stable")[:top_k]
    chunks = [{**cands[i], "ppr_score": float(ppr[i]), "score": float(score[i])} for i in order]
    return {"chunks": chunks, "facts": _facts(g, pr)}