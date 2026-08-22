import heapq
from typing import Any, Optional


class JobQueue:
    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict[str, Any]]] = []
        self._sequence = 0

    def add_job(self, job_id: str, job: dict[str, Any], priority: int = 0) -> None:
        heapq.heappush(self._jobs, (-priority, self._sequence, job_id, job))
        self._sequence += 1

    def get_next_job(self) -> tuple[str, dict[str, Any]] | None:
        if not self._jobs:
            return None

        _, _, job_id, job = heapq.heappop(self._jobs)
        return job_id, job