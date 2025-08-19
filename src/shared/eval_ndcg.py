import json, math, argparse
from typing import Tuple, Set

from src.bot.chunking import chunk_path, merge_short_chunks, process_chunks
from src.retriever.hybrid_qdrant import HybridStore, EmbeddingBackends
from src.retriever.logit_reranker import LogitReranker, LogitWeights

# В формуле использован экспоненциальный gain 2**g - 1, это удобно для многоуровневой релевантности (0/1/2/…), а для бинарной это сводится к 0 или 1.
def dcg_at_k(gains, k=5):
    dcg = 0.0
    for i, g in enumerate(gains[:k], start=1):
        dcg += (2**g - 1.0) / math.log2(i + 1.0)
    return dcg

def ndcg_at_k(ranked_items, relevant_set: Set[Tuple], k=5):
    gains = [1 if it in relevant_set else 0 for it in ranked_items]
    dcg = dcg_at_k(gains, k)
    idcg = dcg_at_k(sorted(gains, reverse=True), k)

    if idcg <= 0:
        return 0.0
    return dcg / idcg

def item_id(payload):
    return (payload.get("doc_id"), payload.get("chunk_idx"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="src/shared/train_queries.jsonl")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6333)
    ap.add_argument("--collection", default="rag_chunks_demo")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--rrf_limit", type=int, default=50)
    ap.add_argument("--weights", default="src/shared/weights.json")
    args = ap.parse_args()

    store = HybridStore(host=args.host, port=args.port, collection=args.collection)
    store.ensure_collection()

    emb = EmbeddingBackends.build()

    if args.weights:
        reranker = LogitReranker(LogitWeights.load(args.weights))
    else:
        reranker = LogitReranker()

    n_rrf, n_rerank, n = 0.0, 0.0, 0
    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = row["qid"]
            owner = row["owner"]
            query = row["query"]
            rel = {(r["doc_id"], r["chunk_idx"]) for r in row["relevant"]}

            # после RRF
            rrf_hits = store.query_hybrid_rrf(query, emb, owner, limit_dense=30, limit_sparse=30, top_k=args.rrf_limit)
            ranked_rrf = [item_id(h.payload) for h in rrf_hits[:args.topk]]
            ndcg_rrf = ndcg_at_k(ranked_rrf, rel, k=args.topk)

            # после логит-реранка
            reranked = reranker.rerank(rrf_hits, query)
            ranked_rerank = [item_id(h.payload) for h in reranked]
            ndcg_lr = ndcg_at_k(ranked_rerank, rel, k=args.topk)

            n_rrf += ndcg_rrf
            n_rerank += ndcg_lr
            n += 1

            print(f"qid={qid}  RRF nDCG@{args.topk}={ndcg_rrf:.3f}  LOGIT nDCG@{args.topk}={ndcg_lr:.3f} delta={ndcg_lr-ndcg_rrf:+.3f}")

    if n:
        print(f"\nMEAN RRF nDCG@{args.topk} = {n_rrf/n:.3f}")
        print(f"MEAN LOGIT nDCG@{args.topk} = {n_rerank/n:.3f} delta={n_rerank/n - n_rrf/n:+.3f}")

if __name__ == "__main__":
    main()
