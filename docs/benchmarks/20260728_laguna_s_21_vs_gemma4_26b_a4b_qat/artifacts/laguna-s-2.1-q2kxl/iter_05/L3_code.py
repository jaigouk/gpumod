import heapq
from typing import Optional, Tuple, Dict, Any

class JobQueue:
    def __init__(self):
        self._queue: list[Tuple[int, int, str, Dict[str, Any]]] = []  # (-priority, insertion_counter, job_id, payload)
        self._counter: int = 0

    def add_job(self, job_id: str, payload: Dict[str, Any], priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, self._counter, job_id, payload))
        self._counter += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._queue:
            return None
        _, _, job_id, payload = heapq.heappop(self._queue)
        return (job_id, payload)