import os, zlib, json, hashlib, re
from dotenv import load_dotenv
import redis
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from src.shared.logger import get_logger
logger = get_logger("retriever/cache")

load_dotenv()

@dataclass
class Hit:
    id: Union[int, str]
    rrf_score: float
    rerank_score: float
    payload: Dict[str, Any]

def dicts_to_hits(points: List[Dict]) -> List[Hit]:
    if not points:
        return []
    if isinstance(points[0], Hit):
        return points
    return [
        Hit(
            id=p.get('id'),
            rrf_score=p.get('rrf_score', 0.0),
            rerank_score=p.get('rerank_score', 0.0),
            payload=p.get('payload', {})
        ) for p in points
    ]

def from_scored_points(points) -> List[Hit]:
    if not points:
        return []
    if isinstance(points[0], Hit):
        return points
    return [Hit(id=p.id, rrf_score=float(p.score), rerank_score=0.0, payload=p.payload) for p in points]

def hits_to_cache_format(hits) -> List[Dict[str, Any]]:
    """
    Преобразует список объектов (у которых есть .id/.score/.payload)
    в JSON-совместимый формат для Redis.
    """
    out = []
    for h in hits:
        out.append({
            "id": h.id,
            "rrf_score": float(getattr(h, "rrf_score", 0.0)),
            "rerank_score": float(getattr(h, "rerank_score", 0.0)),
            "payload": h.payload or {},
        })
    return out

def cache_to_hits(items: List[Dict[str, Any]]) -> List[Hit]:
    """
    Преобразует кэшированный формат обратно в объекты с .id/.scores/.payload.
    """
    return [
        Hit(
            id=item.get("id"),
            rrf_score=float(item.get("rrf_score")),
            rerank_score=float(item.get("rerank_score")),
            payload=(item.get("payload")),
        )
        for item in items
    ]


def normalize_query(s: str) -> str:
    """
    Убирает ведущие/хвостовые пробелы и переводы строк, переводит в нижний регистр.
    """
    return re.sub(r"\s+", " ", s.strip().lower())

class QueryCache:
    def __init__(self):
        self.r = redis.Redis(
            host=os.getenv("REDIS_HOST"),
            port=int(os.getenv("REDIS_PORT")),
            db=int(os.getenv("REDIS_DB")),
            decode_responses=False, # храним bytes (удобно для zlib)
        )
        self.ns = os.getenv("CACHE_NAMESPACE")
        self.ttl = int(os.getenv("CACHE_TTL_SECONDS"))
        self.index_ver = os.getenv("INDEX_VERSION")

    def key(self, owner:int , query: str, top_k: int, rrf_limit: int, limit_dense: int, limit_sparse: int) -> str:
        q = normalize_query(query)
        qh = hashlib.sha1(q.encode("utf-8")).hexdigest()
        return f"{self.ns}:q:{self.index_ver}:{owner}:{top_k}:{rrf_limit}:{limit_dense}:{limit_sparse}:{qh}"

    def get(self, owner: int, query: str, top_k: int, rrf_limit: int, limit_dense: int, limit_sparse: int) -> List[Hit]:
        k = self.key(owner, query, top_k, rrf_limit, limit_dense, limit_sparse)
        raw = self.r.get(k)
        if not raw:
            return None
        try:
            data = json.loads(zlib.decompress(raw).decode("utf-8"))
            return data
        except Exception:
            return None

    def set(self, owner: int, query: str, top_k: int, rrf_limit: int, limit_dense: int, limit_sparse: int, value: str) -> None:
        k = self.key(owner, query, top_k, rrf_limit, limit_dense, limit_sparse)
        try:
            raw = zlib.compress(json.dumps(value, ensure_ascii=False).encode("utf-8"))
            self.r.setex(k, self.ttl, raw)
        except Exception:
            logger.info("При загрузке кэша что-то пошло не так (битые данные/несовместимый формат)")
            logger.info(f"owner={owner}, query={query}")
