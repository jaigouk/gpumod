from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Job:
    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max_attempts

    def run(self, fn: Callable, data) -> tuple[bool, int]:
        attempts = 0
        for _ in range(self.max_attempts):
            attempts += 1
            try:
                fn(data)
                return True, attempts
            except Exception:
                continue
        return False, attempts


class JobQueue:
    def __init__(self, policy=None, *, max_attempts: int | None = None) -> None:
        if isinstance(policy, RetryPolicy):
            self.policy = policy
        elif policy is not None:
            self.policy = RetryPolicy(max_attempts=policy)
        elif max_attempts is not None:
            self.policy = RetryPolicy(max_attempts=max_attempts)
        else:
            self.policy = RetryPolicy()

        self._jobs = {}
        self._pending = []
        self._pending_set = set()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs[job_id] = Job(id=job_id, data=data, priority=priority)
        if job_id not in self._pending_set:
            self._pending.append(job_id)
            self._pending_set.add(job_id)

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._pending:
            return None

        best_index = 0
        best_priority = self._jobs[self._pending[0]].priority

        for index in range(1, len(self._pending)):
            priority = self._jobs[self._pending[index]].priority
            if priority > best_priority:
                best_priority = priority
                best_index = index

        job_id = self._pending.pop(best_index)
        self._pending_set.remove(job_id)
        job = self._jobs[job_id]

        return job.id, job.data

    def _remove_pending(self, job_id: str) -> None:
        if job_id in self._pending_set:
            self._pending_set.discard(job_id)
            self._pending = [jid for jid in self._pending if jid != job_id]

    def process_job(self, job_id: str, processor: Callable) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False

        success, _attempts = self.policy.run(processor, job.data)

        if success:
            self._remove_pending(job_id)

        return success