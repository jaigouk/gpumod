from itertools import count


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._counter = count()

    def add_job(self, job_id: str, data: dict, priority: int = 0) -> None:
        self._jobs.append((priority, next(self._counter), job_id, data))

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None
        min_index = min(range(len(self._jobs)), key=lambda i: (-self._jobs[i][0], self._jobs[i][1]))
        _, _, job_id, data = self._jobs.pop(min_index)
        return job_id, data