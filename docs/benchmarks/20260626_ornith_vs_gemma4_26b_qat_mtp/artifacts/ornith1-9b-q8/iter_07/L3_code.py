class JobQueue:
    def __init__(self):
        self._jobs: dict[int, list[tuple[str, dict]]] = {0: [], 1: [], 2: []}

    def add_job(self, name: str, payload: dict, priority: int = 0) -> None:
        if priority not in self._jobs:
            self._jobs[priority] = []
        self._jobs[priority].append((name, payload))

    def get_next_job(self) -> tuple[str, dict] | None:
        for p in sorted(self._jobs, reverse=True):
            if self._jobs[p]:
                return self._jobs[p].pop(0)
        return None