import torch
import re
import hashlib, uuid
import time
from typing import List, Dict
from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer
from .cache import QueryCache, hits_to_cache_format, cache_to_hits
from .logit_reranker import LogitReranker, LogitWeights

from src.shared.logger import get_logger
logger = get_logger("retriever/hybrid_qdrant")


cache = QueryCache()

try:
    reranker = LogitReranker(LogitWeights.load("src/shared/weights.json"))
except Exception:
    reranker = LogitReranker()

def hits_to_jsonable(hits):
    out = []
    for h in hits:
        out.append({
            "id": h.id,
            "score": float(h.score),
            "payload": h.payload,
        })
    return out

def normalize_for_hash(text: str) -> str:
    """
    Убирает лишние пробелы/переводы строк из текста.
    """
    return re.sub(r"\s+", " ", text.strip())

def chunk_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()

def point_id_from_hash(hash: str) -> str:
    """
    Выдает уникальный id из хэша чанка.
    """
    return str(uuid.UUID(bytes=bytes.fromhex(hash)[:16]))


@dataclass
class EmbeddingBackends:
    dense_model: SentenceTransformer
    sparse_model: SparseTextEmbedding

    @classmethod
    def build(
        cls,
        dense_repo: str = "Alibaba-NLP/gte-multilingual-base",
        sparse_repo: str = "Qdrant/bm25",
        cache_dir: str = "FASTEMBED_CACHE_PATH", # для FastEmbed: FASTEMBED_CACHE_PATH
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        dense_model = SentenceTransformer(dense_repo, trust_remote_code=True, device=device)
        dense_model.max_seq_length = 8192 # нормализуем dense для косинусной метрики
        sparse_model = SparseTextEmbedding(sparse_repo, cache_dir=cache_dir)
        return cls(dense_model, sparse_model)

    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        matrix = self.dense_model.encode(texts, normalize_embeddings=True)
        return matrix.tolist()

    def embed_dense_query(self, text: str) -> List[float]:
        query_vector = self.dense_model.encode([text], normalize_embeddings=True)[0]
        return query_vector.tolist()

    def embed_sparse(self, texts: List[str]):
        return list(self.sparse_model.embed(texts))

    def embed_sparse_query(self, text: str):
        return list(self.sparse_model.embed(text))[0]


class HybridStore:
    def __init__(self, host: str, port: int, collection: str):
        self.client = QdrantClient(host=host, port=port)
        self.collection = collection

    def ensure_collection(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=768, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=True)
                    )
                },
            )

    def delete_collection(self) -> None:
        """
        Удаляет указанную коллекцию из базы Qdrant, если она существует.
        """
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
            logger.info(f"Коллекция '{self.collection}' удалена.")
        else:
            logger.info(f"Коллекция '{self.collection}' не существует.")

    def clear_collection(self) -> None:
        """
        Удаляет все объекты в коллекции, оставляя саму коллекцию пустой.
        """
        if not self.client.collection_exists(self.collection):
            logger.info(f"Коллекция '{self.collection}' не существует.")
            return

        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(must=[])
        )

        logger.info(f"Все данные в коллекции '{self.collection}' удалены.")

    def build_owner_filter(
        self,
        owner: int,
        doc_id: str | None = None,
    ) -> models.Filter:
        """
        Собирает фильтр по владельцу и полям документа.
        """
        must = [models.FieldCondition(key="owners", match=models.MatchAny(any=[owner]))]
        if doc_id is not None:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
        return models.Filter(must=must)

    def scroll_points_by_filter(
        self,
        filter: models.Filter,
        with_vectors: bool = False,
        batch_limit: int = 100,
    ):
        """
        Итерируется по всем точкам, удовлетворяющим фильтру.
        """
        next_page = None
        while True:
            hits, next_page = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=filter,
                limit=batch_limit,
                offset=next_page,
                with_vectors=with_vectors,
                with_payload=True,
            )
            if not hits:
                break
            for h in hits:
                yield h
            if not next_page:
                break

    def delete_owner_data(
        self,
        owner: int,
        doc_id: str | None = None,
        dry_run: bool = False,
    ) -> bool:
        """
        Удаляет владение owner:
        - если у точки несколько owners - убираем owner через set_payload
        - если owner единственный - удаляем точку из коллекции
        Можно сузить область до doc_id.
        """
        if not self.client.collection_exists(self.collection):
            logger.info(f"Коллекция '{self.collection}' не существует.")
            return True

        filter = self.build_owner_filter(owner, doc_id=doc_id)

        to_delete_ids = []
        to_update = []
        scanned = 0

        for point in self.scroll_points_by_filter(filter, with_vectors=False):
            scanned += 1
            payload = point.payload
            owners = payload.get("owners")
            if owner in owners:
                if len(owners) > 1:
                    new_owners = [o for o in owners if o != owner]
                    new_payload = dict(payload)
                    new_payload["owners"] = new_owners
                    to_update.append((point.id, new_payload))
                else:
                    to_delete_ids.append(point.id)

        updated = 0
        deleted = 0

        if dry_run:
            logger.info(
                f"[dry_run] нашёл точек: {scanned}, к обновлению owners: {len(to_update)}, к удалению: {len(to_delete_ids)}"
            )
            return

        # обновляем payload по одному id
        for pid, pl in to_update:
            self.client.set_payload(
                collection_name=self.collection,
                payload=pl,
                points=[pid],
                wait=True,
            )
            updated += 1

        # удаляем точки, где owner был единственным
        if to_delete_ids:
            BATCH = 5000
            deleted = 0

            def iter_batches(seq, batch_size: int):
                for i in range(0, len(seq), batch_size):
                    yield seq[i:i + batch_size]

            for part_ids in iter_batches(to_delete_ids, BATCH):
                attempt, max_attempts, delay = 1, 3, 1
                while True:
                    try:
                        self.client.delete(
                            collection_name=self.collection,
                            points_selector=models.PointIdsList(points=part_ids),
                            wait=True # дожидаемся завершения операции
                        )
                        deleted += len(part_ids)
                        break
                    except Exception as e:
                        if attempt >= max_attempts:
                            logger.warning(f"Не удалось удалить батч ({len(part_ids)} ids): {e}")
                            break
                        time.sleep(delay)
                        attempt += 1

        logger.info(
            f"Удаление для owner={owner} завершено: scanned={scanned}, updated={updated}, deleted={deleted}"
        )

        return deleted + updated == 0

    def inspect_collection(self, owner: int = -1, limit: int = 10_000) -> List[str]:
        """
        Быстрый вывод нескольких точек для даного владельца: id, owners, doc_id, file_name, фрагмент текста.
        """
        if not self.client.collection_exists(self.collection):
            logger.info(f"Коллекция '{self.collection}' не существует.")
            return
        
        filter = None
        if owner != -1:
            filter = self.build_owner_filter(owner)

        shown = 0
        all_docs = []
        for p in self.scroll_points_by_filter(filter, with_vectors=False, batch_limit=200):
            all_docs.append(p.payload.get('doc_id'))

            logger.info(f"ID={p.id} owners={p.payload.get('owners')}, doc_id={p.payload.get('doc_id')}")
            logger.info(f"text={p.payload.get('text')[:100]}...")
            shown += 1
            if shown >= limit:
                break
        if shown == 0:
            logger.info(f"Для owner={owner} записей не найдено.")

        return list(set(all_docs))

    def upsert_chunks(
        self,
        owner: int,
        texts: List[str],
        payloads: List[Dict],
        emb: EmbeddingBackends,
        batch_size: int = 128,
    ) -> None:
        """
        Для каждого текста считает dense + sparse и грузит в одну коллекцию.
        """
        self.ensure_collection()
        n = len(texts)

        hashes = [chunk_hash(t) for t in texts]
        ids = [point_id_from_hash(h) for h in hashes]

        existing = self.client.retrieve(
            collection_name=self.collection,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
        existing_by_id = {p.id: p for p in existing}

        to_set_payload = []
        new_texts, new_ids, new_payloads = [], [], []

        for text, pid, hash, pl in zip(texts, ids, hashes, payloads):
            if pid in existing_by_id:
                # уже есть - проверяем owners
                existing_pl = existing_by_id[pid].payload
                existing_owners = existing_pl.get("owners", [])
                
                if owner not in existing_owners:
                    # cоздаем копию payload и обновляем owners
                    updated_pl = existing_pl.copy()
                    updated_pl["owners"] = existing_owners + [owner]
                    to_set_payload.append((pid, updated_pl))
            else:
                # новый - создаем payload с нуля
                new_pl = {
                    "text": text,
                    "chunk_hash": hash,
                    "owners": [owner],
                }
                # rопируем дополнительные поля из исходного payload
                new_pl.update({k: v for k, v in pl.items() if k not in new_pl})
                new_texts.append(text)
                new_ids.append(pid)
                new_payloads.append(new_pl)

        if to_set_payload:
            payloads = [pl for _, pl in to_set_payload]
            points = [pid for pid, _ in to_set_payload]

            for pid, pl in zip(points, payloads):
                self.client.set_payload(
                    collection_name=self.collection,
                    payload=pl,
                    points=[pid],
                    wait=True,
                )

        if new_texts:
            dense_vecs = emb.embed_dense(new_texts)
            sparse_vecs = emb.embed_sparse(new_texts)

            points = []
            for pid, text, dv, sv, pl in zip(new_ids, new_texts, dense_vecs, sparse_vecs, new_payloads):
                points.append(
                    models.PointStruct(
                        id=pid,
                        vector={
                            "dense": dv,
                            "bm25": models.SparseVector(indices=sv.indices, values=sv.values),
                        },
                        payload=pl,
                    )
                )
            for i in range(0, len(points), batch_size):
                self.client.upsert(self.collection, points=points[i:i+batch_size])

        logger.info(f"Обновлено {len(to_set_payload)} существующих чанков")
        logger.info(f"Добавлено {len(new_texts)} новых чанков для owner={owner}")

    def query_hybrid_rrf(
        self,
        query: str,
        emb: EmbeddingBackends,
        owner: int,
        limit_dense: int = 30,
        limit_sparse: int = 30,
        top_k: int = 5,
        rrf_limit: int = 50,
    ):
        cached = cache.get(owner, query, top_k, rrf_limit, limit_dense, limit_sparse)
        if cached:
            logger.info(f"CACHE FOR owner={owner}, query={query}")
            return cache_to_hits(cached)

        self.ensure_collection()
        q_dense = emb.embed_dense_query(query)
        q_sparse = emb.embed_sparse_query(query)

        qfilter = models.Filter(
            must=[models.FieldCondition(key="owners", match=models.MatchAny(any=[owner]))]
        )

        res = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(using="dense", query=q_dense, limit=limit_dense, filter=qfilter),
                models.Prefetch(using="bm25",
                                query=models.SparseVector(indices=q_sparse.indices, values=q_sparse.values),
                                limit=limit_sparse, filter=qfilter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            with_payload=True,
            limit=rrf_limit,
        )
        hits = res.points
        hits = reranker.rerank(hits, query)

        if hits:
            jsonable = hits_to_cache_format(hits)
            cache.set(owner, query, top_k, rrf_limit, limit_dense, limit_sparse, jsonable)

        return hits
