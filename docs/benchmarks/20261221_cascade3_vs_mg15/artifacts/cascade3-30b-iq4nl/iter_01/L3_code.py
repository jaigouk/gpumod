from collections import deque
from typing import Optional, Tuple, Dict


class JobQueue:
    def __init__(self):
        self.priority_levels = {
            0: deque(),
            1: deque(),
            2: deque()
        }

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        if priority not in self.priority_levels:
            raise ValueError("Priority must be 0, 1, or 2")
        self.priority_levels[priority].append((name, data))

    def get_next_job(self) -> Optional[Tuple[str, dict]]:
        for priority in [2, 1, 0]:
            if self.priority_levels[priority]:
                return self.priority_levels[priority].popleft()
        return None


# Example usage
queue = JobQueue()
queue.add_job("normal", {"type": "normal"}, priority=0)
queue.add_job("critical", {"type": "critical"}, priority=2)
queue.add_job("high", {"type": "high"}, priority=1)

job = queue.get_next_job()  # Returns critical job first