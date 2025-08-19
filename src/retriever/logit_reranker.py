import json, math, re
from dataclasses import dataclass
from typing import Dict, List, Optional

from .cache import Hit, from_scored_points

WORD = re.compile(r"\w{2,}")

def tokens(text: str) -> set[str]:
    return set(WORD.findall((text or "").lower()))

def features_from_hit(hit, query: str) -> Dict[str, float]:
    """
    Сборка признаков для логит-скорера.
      - rrf: базовый score после RRF
      - overlap: доля пересечения токенов запроса и документа
      - len_pen: штраф за слишком длинные чанки=
    """
    text = (hit.payload or {}).get("text", "") or ""
    q_tokens = tokens(query)
    d_tokens = tokens(text)
    overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
    len_pen = min(len(text) / 1200.0, 1.0)
    return {
        "rrf": float(getattr(hit, "rrf_score", 0.0)),
        "overlap": float(overlap),
        "len_pen": float(len_pen),
    }

@dataclass
class LogitWeights:
    bias: float
    weights: Dict[str, float]  # ключи: "rrf", "overlap", "len_pen"

    def calculate_score(self, feats: Dict[str, float]) -> float:
        z = self.bias
        for k, w in self.weights.items():
            z += w * float(feats.get(k, 0.0))
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def fixed_default(cls) -> "LogitWeights":
        return cls(
            bias=-1.0,
            weights={"rrf": 2.0, "overlap": 1.0, "len_pen": -0.5},
        )

    @classmethod
    def load(cls, path: str) -> "LogitWeights":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(bias=float(data["bias"]), weights={k: float(v) for k, v in data["weights"].items()})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"bias": self.bias, "weights": self.weights}, f, ensure_ascii=False, indent=2)

class LogitReranker:
    def __init__(self, weights: Optional[LogitWeights] = None):
        if weights:
            self.weights = weights
        else:
            self.weights = LogitWeights.fixed_default()

    def rerank(self, hits, query: str, top_k: int = 5) -> List[Hit]:
        hits = from_scored_points(hits)
        for h in hits:
            feats = features_from_hit(h, query)
            h.rerank_score = self.weights.calculate_score(feats)
        hits.sort(key=lambda x: x.rerank_score, reverse=True)
        return hits[:top_k]
