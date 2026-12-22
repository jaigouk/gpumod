from collections import deque
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Job:
    name: str
    data: dict
    priority: int
    timestamp: float = field(default_factory=lambda: None)

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = 0.0

    def __lt__(self, other):
        return self.timestamp < other.timestamp

class JobQueue:
    def __init__(self):
        self.high_priority_queue: deque = deque()
        self.normal_priority_queue: deque = deque()
        self.low_priority_queue: deque = deque()

    def add_job(self, name: str, data: dict, priority: int = 0) -> None:
        job = Job(name=name, data=data, priority=priority)
        if priority == 1:
            self.normal_priority_queue.append(job)
        elif priority == 2:
            self.high_priority_queue.append(job)
        else:
            self.low_priority_queue.append(job)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        if self.high_priority_queue:
            job = self.high_priority_queue.popleft()
            return (job.name, job.data)
        elif self.normal_priority_queue:
            job = self.normal_priority_queue.popleft()
            return (job.name, job.data)
        elif self.low_priority_queue:
            job = self.low_priority_queue.popleft()
            return (job.name, job.data)
        else:
            return None