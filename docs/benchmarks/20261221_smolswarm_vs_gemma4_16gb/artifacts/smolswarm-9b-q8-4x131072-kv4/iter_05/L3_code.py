from dataclasses import dataclass, field
from typing import Optional
import heapq
from collections import OrderedDict


@dataclass(order=True)
class PrioritizedJob:
    # Negate priority so higher priority numbers become "smaller" in heap ordering
    priority: int
    # Use insertion order as tie-breaker via index; negate to maintain FIFO with negated priority
    order: int
    name: str
    arguments: dict = field(compare=False)
    processed: bool = field(compare=False, default=False)


class JobQueue:
    def __init__(self):
        self._heap: list[PrioritizedJob] = []
        self._order_counter: int = 0
        self._task_dict: dict[str, PrioritizedJob] = {}

    def add_job(self, name: str, arguments: dict, priority: int = 0) -> None:
        job = PrioritizedJob(
            priority=-priority,  # Negate for max-heap behavior
            order=self._order_counter,
            name=name,
            arguments=arguments
        )
        self._order_counter += 1

        # If job with same name already exists (newer), replace it
        if name in self._task_dict:
            self._task_dict[name].arguments = arguments
            self._task_dict[name].order = job.order
        else:
            self._task_dict[name] = job

        heapq.heappush(self._heap, job)

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        while self._heap:
            job = heapq.heappop(self._heap)
            if job.name in self._task_dict and not job.processed:
                # Remove processed jobs from the dict and heap
                del self._task_dict[job.name]
                return (job.name, job.arguments)
        return None