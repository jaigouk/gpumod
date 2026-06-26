from collections import OrderedDict


class JobQueue:
    def __init__(self):
        self._jobs = []
        self._insertion_counter = 0

    def add_job(self, name: str, params: dict, priority: int = 0) -> None:
        self._jobs.append({
            'name': name,
            'params': params,
            'priority': priority,
            'insertion_order': self._insertion_counter,
        })
        self._insertion_counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._jobs:
            return None

        # Sort by priority descending, then insertion order ascending (FIFO)
        self._jobs.sort(key=lambda job: (-job['priority'], job['insertion_order']))

        job = self._jobs.pop(0)
        return (job['name'], job['params'])

    def __len__(self) -> int:
        return len(self._jobs)