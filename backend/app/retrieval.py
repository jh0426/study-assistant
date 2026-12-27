import re
from rank_bm25 import BM25Okapi

from app.config import COLLECTION_NAME
from app.ingestion import embed_texts, get_qdrant_client, load_corpus


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def search_vector(query: str, top_k: int = 10) -> list[dict]:
    qdrant = get_qdrant_client()
    existing_cols = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in existing_cols:
        return []

    query_vec = embed_texts([query])[0]
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
    ).points

    results = []
    for h in hits:
        item = dict(h.payload)
        item["score"] = float(h.score)
        results.append(item)
    return results


def search_bm25(query: str, top_k: int = 10) -> list[dict]:
    corpus = load_corpus()
    if not corpus:
        return []

    tokenized_corpus = [tokenize(doc["text"]) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(tokenize(query))

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for idx in ranked_indices:
        if scores[idx] <= 0:
            continue
        item = dict(corpus[idx])
        item["score"] = float(scores[idx])
        results.append(item)
    return results


def reciprocal_rank_fusion(
    vector_results: list[dict], bm25_results: list[dict], k: int = 60, top_k: int = 5
) -> list[dict]:
    fused_scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}

    for rank, doc in enumerate(vector_results, start=1):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, doc in enumerate(bm25_results, start=1):
        doc_id = doc["id"]
        doc_map[doc_id] = doc
        fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
    final = []
    for cid in ranked_ids:
        item = dict(doc_map[cid])
        item["score"] = round(fused_scores[cid], 5)
        final.append(item)
    return final


def retrieve(query: str, mode: str = "hybrid", top_k: int = 5) -> list[dict]:
    if mode == "vector":
        return search_vector(query, top_k=top_k)
    if mode == "bm25":
        return search_bm25(query, top_k=top_k)

    # Mặc định: hybrid (lấy rộng hơn rồi gộp bằng RRF)
    vec_res = search_vector(query, top_k=top_k * 2)
    bm25_res = search_bm25(query, top_k=top_k * 2)
    return reciprocal_rank_fusion(vec_res, bm25_res, top_k=top_k)
