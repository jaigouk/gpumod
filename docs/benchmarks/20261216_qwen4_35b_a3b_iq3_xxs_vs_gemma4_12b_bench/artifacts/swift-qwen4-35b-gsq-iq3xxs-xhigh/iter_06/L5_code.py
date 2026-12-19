"""Composable job queue with retry/backoff support."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    """A single unit of work."""

    id: str
    data: dict
    priority: int = 0
    retries: int = 0


class RetryPolicy:
    """Retries a callable with exponential backoff (no real sleeping)."""

    def __init__(self, max_attempts: int = 4) -> None:
        self.max_attempts = max(1, max_attempts)

    def backoff(self, attempt: int) -> float:
        """Delay that *would* be applied before retry `attempt` (seconds)."""
        return float(2 ** max(0, attempt - 1)) * 0.01

    def run(self, fn: Callable, data: Any) -> tuple[bool, int]:
        attempts = 0
        while attempts < self.max_attempts:
            attempts += 1
            try:
                fn(data)
            except Exception:
                continue
            return True, attempts
        return False, attempts


@dataclass
class JobQueue:
    """Priority queue of :class:`Job` objects, processed via a :class:`RetryPolicy`."""

    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    _entries: list[tuple[int, int, Job]] = field(default_factory=list, repr=False)
    _counter: itertools.count = field(default_factory=itertools.count, repr=False)

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._entries.append((priority, next(self._counter), Job(job_id=job_id, data=data, priority=priority)))

    def _find(self, job_id: str) -> tuple[int, int, Job] | None:
        best = None
        for entry in self._entries:
            if entry[2].id == job_id:
                if best is None or entry[:2] < best[:2]:
                    best = entry
        return best

    def get_next_job(self) -> tuple[str, dict] | None:
        """Peek at the highest-priority job (FIFO within equal priority)."""
        if not self._entries:
            return None
        _, _, job = min(self._entries, key=lambda e: (e[0], e[1]))
        return job.id, job.data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        """Run `processor` for `job_id` using the composed RetryPolicy."""
        entry = self._find(job_id)
        if entry is None:
            return False
        job = entry[2]
        success, attempts = self.retry_policy.run(processor, job.data)
        job.retries = attempts - 1
        if success:
            self._entries.remove(entry)
        return success

    def __len__(self) -> int:
        return len(self._entries)