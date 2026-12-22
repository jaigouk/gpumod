import dataclasses
import heapq
import time
from collections import OrderedDict
from typing import Callable, Any


@dataclasses.dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        last_exception = None
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception as e:
                last_exception = e
                time.sleep(0.1)  # simulate backoff, no real blocking needed strictly but keeping spirit

        if last_exception:
            raise last_exception
        return False, attempts


class JobQueue:
    def __init__(self):
        self._jobs_by_priority: dict[int, OrderedDict] = OrderedDict()
        self._heap: list[tuple[int, int, str]] = []
        self._counter = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if priority not in self._jobs_by_priority:
            self._jobs_by_priority[priority] = OrderedDict()
            heapq.heappush(self._heap, (priority, self._counter, job_id))
            self._counter += 1
        self._jobs_by_priority[priority][job_id] = Job(id=job_id, data=data, priority=priority, retries=0)

    def process_job(self, job_id: str, processor: Callable) -> bool:
        retry_policy = RetryPolicy()
        job = self._get_job_by_id(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        retry_policy.run(processor, job.data)
        return True

    def get_next_job(self) -> tuple[str, dict] | None:
        while self._heap:
            priority, _, job_id = heapq.heappop(self._heap)
            if job_id in self._jobs_by_priority[priority]:
                job = self._jobs_by_priority[priority][priority][job_id]
                return job.id, job.data

        try:
            priority, _, job_id = heapq.heappop(self._heap)
        except IndexError:
            return None

        if job_id in self._jobs_by_priority[priority]:
            job = self._jobs_by_priority[priority][job_id]
            data = job.data
            self._jobs_by_priority[priority].pop(job_id)
            return job.id, data

        return None

    def _get_job_by_id(self, job_id: str):
        for jobs in self._jobs_by_priority.values():
            if job_id in jobs:
                return jobs[job_id]
        return None