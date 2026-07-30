import heapq

class JobQueue:
    def __init__(self):
        self.jobs = []
        self._count = 0

    def add_job(self, name: str, job_data: dict, priority: int = 0) -> None:
        entry = (-priority, self._count, name, job_data)
        heapq.heappush(self.jobs, entry)
        self._count += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self.jobs:
            return None
        _, _, name, data = heapq.heappop(self.jobs)
        return (name, data)