import itertools


class JobQueue:
    def __init__(self):
        self._jobs: list[tuple[int, int, str, dict]] = []
        self._counter: itertools.count = itertools.count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        """Add a job with the given priority. Higher priority is processed first."""
        if not isinstance(priority, int):
            raise TypeError(f"Priority must be an integer, got {type(priority).__name__}")
        seq = next(self._counter)
        # Sort by: higher priority first (negate), then insertion order ascending
        self._jobs.append((priority, seq, job_id, data))
        self._jobs.sort(key=lambda j: (-j[0], j[1]))

    def get_next_job(self) -> tuple[str, dict] | None:
        """Remove and return the highest-priority job as (job_id, data), or None if empty."""
        if not self._jobs:
            return None
        _, _, job_id, data = self._jobs.pop(0)
        return (job_id, data)

    def peek_next_job(self) -> tuple[str, dict] | None:
        """Return the highest-priority job without removing it."""
        if not self._jobs:
            return None
        _, _, job_id, data = self._jobs[0]
        return (job_id, data)

    def __len__(self) -> int:
        return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self._jobs) == 0


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # ('critical', {'type': 'critical'})
    print(queue.get_next_job())  # ('high', {'type': 'high'})
    print(queue.get_next_job())  # ('normal', {'type': 'normal'})
    print(queue.get_next_job())  # None