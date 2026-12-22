from typing import Optional, Tuple, Dict, Any

class JobQueue:
    def __init__(self):
        # Stores jobs as tuples: (priority, job_name, job_data)
        self.jobs: list[tuple[int, str, Dict[str, Any]]] = []

    def add_job(self, job_name: str, job_data: Dict[str, Any], priority: int = 0) -> None:
        self.jobs.append((priority, job_name, job_data))

    def get_next_job(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self.jobs:
            return None

        # Find the highest priority level currently in the queue
        max_priority = max(job[0] for job in self.jobs)

        # Iterate to find the first job matching that priority (maintaining FIFO order)
        for i, (p, name, data) in enumerate(self.jobs):
            if p == max_priority:
                self.jobs.pop(i)
                return name, data

        return None

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("normal", {"type": "normal"}, priority=0)
    queue.add_job("critical", {"type": "critical"}, priority=2)
    queue.add_job("high", {"type": "high"}, priority=1)

    job = queue.get_next_job() 
    # Returns ("critical", {"type": "critical"})