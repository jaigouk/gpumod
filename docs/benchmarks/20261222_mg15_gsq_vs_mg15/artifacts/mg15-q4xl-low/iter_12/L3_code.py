import heapq
from collections import Counter
from typing import Dict, Optional, Tuple


class JobQueue:
    def __init__(self) -> None:
        self._heap: list[Tuple[int, int, str, dict]] = []
        self._counter: Counter = Counter()

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        self._counter["sequence"] += 1
        heapq.heappush(self._heap, (-priority, self._counter["sequence"], job_id, payload))

    def get_next_job(self) -> Tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, job_id, payload = heapq.heappop(self._heap)
        return job_id, payload