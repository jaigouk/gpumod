import itertools
from typing import Any


class JobQueue:
    def __init__(self):
        self._jobs: list[tuple[int, int, str, dict]] = []
        self._counter = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("Priority must be an integer")
        if priority < 0 or priority > 2:
            raise ValueError("Priority must be 0 (Normal), 1 (High), or 2 (Critical)")
        sequence = next(self._counter)
        self._jobs.append((priority, sequence, job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        # Sort by priority descending, then by insertion order ascending (FIFO)
        self._jobs.sort(key=lambda x: (-x[0], x[1]))
        _, _, job_id, data = self._jobs.pop(0)
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._jobs)

    def __bool__(self) -> bool:
        return bool(self._jobs)