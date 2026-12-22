import heapq
from typing import Optional, Tuple, Dict, Any

class JobQueue:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, str, Dict[str, Any]]] = []
        self._seq: int = 0

    def add_job(self, job_id: str, job_data: Dict[str, Any], priority: int = 0) -> None:
        heapq.heappush(self._heap, (-priority, self._seq, job_id, job_data))
        self._seq += 1

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self._heap:
            return None
        _, _, job_id, job_data = heapq.heappop(self._heap)
        return job_id, job_data