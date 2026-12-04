import heapq
from itertools import count


class JobQueue:
    def __init__(self):
        self._heap = []
        self._counter = count()  # ensures FIFO for same priority

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer")
        heapq.heappush(
            self._heap,
            (-priority, next(self._counter), name, data),
        )

    def get_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, data = heapq.heappop(self._heap)
        return (name, data)

    def __len__(self) -> int:
        return len(self._heap)

    def peek_next_job(self) -> tuple[str, dict] | None:
        if not self._heap:
            return None
        _, _, name, data = self._heap[0]
        return (name, data)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    print(queue.get_next_job())  # critical
    print(queue.get_next_job())  # high
    print(queue.get_next_job())  # normal
    print(queue.get_next_job())  # None