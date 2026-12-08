from collections import deque


class JobQueue:
    def __init__(self):
        self._queues = {}

    def add_job(self, name: str, job_data: dict, priority: int = 0) -> None:
        self._queues.setdefault(priority, deque()).append((name, job_data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._queues:
            return None

        priority = max(self._queues)
        name, job_data = self._queues[priority].popleft()

        if not self._queues[priority]:
            del self._queues[priority]

        return name, job_data