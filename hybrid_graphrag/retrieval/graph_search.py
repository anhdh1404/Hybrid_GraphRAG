# Truy xuất graph: seed từ unit/H gần câu hỏi nhất, PPR trên G3, điểm chunk = PPR mass tới chunk.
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


@lru_cache(maxsize=4)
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

    # Trọng số cho PPR: relation dùng weight (số lần xuất hiện), chia theo bậc của entity hub.
    deg = dict(g.degree())
    pg = nx.Graph()
    pg.add_nodes_from(g.nodes())
    for a, b, d in g.edges(data=True):
        hub = 1.0
        for x in (a, b):
            if g.nodes[x].get("kind") == "entity":
                hub = max(hub, math.log(1 + deg[x]))
        pg.add_edge(a, b, w=float(d.get("weight", 1.0)) / hub)

    row = {n: i for i, n in enumerate(ids)}
    chunk_nodes = [n for n, d in g.nodes(data=True) if d.get("kind") == "chunk"]
    return g, pg, ids, emb, row, chunk_nodes


def retrieve_graph(question: str, domain: str, source: str | None, top_k: int) -> dict:
    g, pg, ids, emb, row, chunk_nodes = load_g3(domain, source)

    q = embed_query(question)
    sims = emb @ np.asarray(q, dtype="float32").reshape(-1)
    m = min(SEEDS, len(sims))
    top = np.argpartition(-sims, m - 1)[:m]
    top = top[np.argsort(-sims[top])]
    w = np.exp((sims[top] - sims[top].max()) / SEED_TEMP)
    w = w / w.sum()
    pers = {ids[i]: float(x) for i, x in zip(top, w)}

    pr = nx.pagerank(pg, alpha=ALPHA, personalization=pers, weight="w")

    db = get_db(domain, source)
    ranked = sorted(chunk_nodes, key=lambda n: pr.get(n, 0.0), reverse=True)[:top_k]
    chunks = [{**db.get_chunk(g.nodes[n]["chunk_id"]), "score": float(pr.get(n, 0.0))} for n in ranked]

    units = sorted((n for n in pr if g.nodes[n].get("kind") == "unit"), key=pr.get, reverse=True)[:FACTS]
    comms = sorted(
        (n for n in pr if g.nodes[n].get("kind") == "community" and g.nodes[n].get("description")),
        key=pr.get, reverse=True)[:COMM_FACTS]
    facts = [g.nodes[n]["text"] for n in units] + [f"[Chủ đề] {g.nodes[n]['description']}" for n in comms]

    return {"chunks": chunks, "facts": facts}