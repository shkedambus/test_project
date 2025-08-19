import json, argparse
import numpy as np

from sklearn.linear_model import LogisticRegression
from src.bot.chunking import chunk_path, merge_short_chunks, process_chunks
from src.retriever.hybrid_qdrant import HybridStore, EmbeddingBackends
from src.retriever.logit_reranker import features_from_hit, LogitWeights

def item_id(payload):
    return (payload.get("doc_id"), payload.get("chunk_idx"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="src/shared/train_queries.jsonl")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6333)
    ap.add_argument("--collection", default="rag_chunks_demo")
    ap.add_argument("--topk_candidates", type=int, default=50)
    ap.add_argument("--out", default="src/shared/weights.json")
    args = ap.parse_args()

    store = HybridStore(host=args.host, port=args.port, collection=args.collection)
    store.ensure_collection()

    emb = EmbeddingBackends.build()

    X, y, groups = [], [], []

    with open(args.data, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = row["qid"]
            owner = row["owner"]
            query = row["query"]
            rel = {(r["doc_id"], r["chunk_idx"]) for r in row["relevant"]}

            hits = store.query_hybrid_rrf(query, emb, owner, limit_dense=30, limit_sparse=30, top_k=args.topk_candidates)
            for h in hits:
                feats = features_from_hit(h, query)
                X.append([feats["rrf"], feats["overlap"], feats["len_pen"]])
                y.append(1 if item_id(h.payload) in rel else 0)
                groups.append(qid)

    if not X:
        print("нет данных для обучения")
        return

    X = np.asarray(X, float)
    y = np.asarray(y, int)

    # Обучаем логиcтическую регрессию
    model = LogisticRegression(max_iter=300, class_weight="balanced")
    model.fit(X, y)

    # Вывод коэффициентов
    bias = float(model.intercept_[0])
    w_rrf, w_ov, w_len = map(float, model.coef_[0])
    print("trained weights:", {"bias": bias, "rrf": w_rrf, "overlap": w_ov, "len_pen": w_len})

    LogitWeights(bias=bias, weights={"rrf": w_rrf, "overlap": w_ov, "len_pen": w_len}).save(args.out)
    print(f"Веса сохранены в {args.out}")

if __name__ == "__main__":
    main()
