import time
import json
import numpy as np
from collections import defaultdict, deque
from typing import Dict, Deque, Any
from datetime import datetime

class Metrics:
    """
    Сборщик метрик по стадиям пайплайна mini-RAG:
      - retrieve : запрос -> получен контекст (hits)
      - summarize : старт суммаризации -> готов ответ
      - full : запрос -> готов финальный ответ
    Дополнительно: доля ответов без контекста (no_context_rate).
    """
    def __init__(self, window: int = 1000):
        self.window = window
        self.metrics_file = "src/shared/metrics.json"
        # По каждой стадии держим кольцевой буфер последних N измерений
        self.latencies_ms: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.total = 0
        self.no_ctx = 0

    def timeit(self, stage: str):
        """
        Запускает таймер для заданной стадии. Вернёт функцию stop(no_context=False),
        которая запишет время и (если stage == 'full') обновит total/no_ctx.
        """
        start = time.perf_counter()

        def stop(no_context: bool = False) -> float:
            dt = (time.perf_counter() - start) * 1000.0
            self.latencies_ms[stage].append(dt)
            if stage == "full":
                self.total += 1
                if no_context:
                    self.no_ctx += 1
            return dt

        return stop

    def p95_ms(self, stage: str, value: int = 95) -> float:
        buf = self.latencies_ms.get(stage)
        if not buf:
            return 0.0
        return float(np.percentile(list(buf), value))

    def no_context_rate(self) -> float:
        if not self.total:
            return 0.0
        return self.no_ctx / self.total

    def snapshot(self) -> Dict[str, Any]:
        """
        Обновляет файл с метриками и возвращает текущий срез.
        """
        snapshot_data = {
            "timestamp": datetime.now().isoformat(),
            "stages": {s: {"p95": self.p95_ms(s)} for s in ["retrieve", "summarize", "full"]},
            "no_context_rate": self.no_context_rate(),
            "observations": self.total,
            "no_context_count": self.no_ctx
        }

        with open(self.metrics_file, 'w', encoding='utf-8') as f:
            json.dump(snapshot_data, f, indent=2, ensure_ascii=False)

        return snapshot_data

    def reset(self):
        self.latencies_ms.clear()
        self.total = 0
        self.no_ctx = 0
