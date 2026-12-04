import heapq
from collections import defaultdict


class JobQueue:
    def __init__(self):
        self._counter = 0
        self._heap = []  # List of tuples: (-priority, counter, job_id, job_data)
        self._jobs = {}  # Map from job_id to (job_data, priority)

    def add_job(self, job_id: str, job_data: dict, priority: int = 0):
        """Add a job to the queue with an optional priority."""
        heapq.heappush(self._heap, (-priority, self._counter, job_id, job_data))
        self._jobs[job_id] = (job_data, priority)
        self._counter += 1

    def get_next_job(self) -> tuple[str, dict] | None:
        """Get the highest priority job. Returns (job_id, job_data) or None if empty."""
        while self._heap:
            neg_priority, counter, job_id, job_data = heapq.heappop(self._heap)
            # Check if this job is still valid (not already removed)
            if job_id in self._jobs and self._jobs[job_id][1] == -neg_priority:
                del self._jobs[job_id]
                return (job_id, job_data)
        return None

    def remove_job(self, job_id: str) -> bool:
        """Remove a job from the queue. Returns True if removed, False otherwise."""
        if job_id in self._jobs:
            del self._jobs[job_id]
            return True
        return False

    def __len__(self):
        return len(self._jobs)

    def is_empty(self) -> bool:
        return len(self._jobs) == 0