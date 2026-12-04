import heapq
from itertools import count

class JobQueue:
    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict]] = []
        self._sequence = count(0)

    def add_job(self, job_id: str, payload: dict, priority: int = 0) -> None:
        heapq.heappush(
            self._jobs,
            (-priority, next(self._sequence), job_id, payload),
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        _, _, job_id, payload = heapq.heappop(self._jobs)
        return job_id, payload