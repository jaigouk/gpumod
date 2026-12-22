import heapq


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[int, int, str, dict]] = []
        self._counter = 0

    def add_job(self, name: str, data: dict | None = None, priority: int = 0) -> None:
        if data is None:
            data = {}
        heapq.heappush(self._heap, (-priority, self._counter, name, data))
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return (name, data)

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)