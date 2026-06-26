from typing import Optional, Tuple, Dict


class JobQueue:
    def __init__(self) -> None:
        self._jobs: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        self._counter += 1
        self._jobs.append((priority, self._counter, name, data))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        if not self._jobs:
            return None
        # Sort by priority descending, then insertion order ascending
        self._jobs.sort(key=lambda x: (-x[0], x[1]))
        return (self._jobs[0][2], self._jobs[0][3])

    def _pop(self) -> tuple[int, int, str, dict]:
        self._jobs.sort(key=lambda x: (-x[0], x[1]))
        return self._jobs.pop(0)