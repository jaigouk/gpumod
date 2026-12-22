import heapq
from collections import deque
from dataclasses import dataclass
from typing import Optional

@dataclass(order=True)
class PriorityJob:
    priority: int
    sequence: int
    job_name: str
    job_data: dict

    def __post_init__(self):
        self.sequence = self.sequence  # Ensure sequence is kept

class JobQueue:
    def __init__(self):
        self._heap: list[PriorityJob] = []
        self._sequence = 0

    def add_job(self, job_name: str, job_data: dict, priority: int = 0) -> None:
        job = PriorityJob(
            priority=priority,
            sequence=self._sequence,
            job_name=job_name,
            job_data=job_data
        )
        self._sequence += 1
        heapq.heappush(self._heap, job)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if not self._heap:
            return None
        job = heapq.heappop(self._heap)
        return (job.job_name, job.job_data)