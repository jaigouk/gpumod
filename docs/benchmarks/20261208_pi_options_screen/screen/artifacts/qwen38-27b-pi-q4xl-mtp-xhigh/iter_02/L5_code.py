from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4):
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for _ in range(max(0, self.max_attempts)):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self, retry_policy: RetryPolicy | None = None):
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._jobs: dict[str, Job] = {}
        self._pending_ids: set[str] = set()
        self._versions: dict[str, int] = {}
        self._heap: list[tuple[int, int, str, int]] = []
        self._seq = 0

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        version = self._versions.get(job_id, 0) + 1
        self._versions[job_id] = version
        self._jobs[job_id] = Job(job_id, data, priority)
        self._pending_ids.add(job_id)
        heapq.heappush(self._heap, (-priority, self._seq, job_id, version))
        self._seq += 1

    def _pop_next_job_id(self) -> str | None:
        while self._heap:
            _, _, job_id, version = heapq.heappop(self._heap)
            if job_id in self._pending_ids and self._versions.get(job_id) == version:
                return job_id
        return None

    def get_next_job(self) -> tuple[str, dict] | None:
        job_id = self._pop_next_job_id()
        if job_id is None:
            return None
        self._pending_ids.discard(job_id)
        job = self._jobs[job_id]
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, attempts_made = self.retry_policy.run(processor, job.data)
        job.retries += max(0, attempts_made - 1)
        self._pending_ids.discard(job_id)
        return success