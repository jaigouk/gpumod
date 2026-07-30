from collections import defaultdict, deque

class JobQueue:
    def __init__(self):
        self.queues = defaultdict(deque)

    def add_job(self, name: str, job_data: dict, priority: int = 0):
        self.queues[priority].append((name, job_data))

    def get_next_job(self):
        for priority in sorted(self.queues.keys(), reverse=True):
            if self.queues[priority]:
                return self.queues[priority].popleft()
        return None