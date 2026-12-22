import collections.abc

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.data = {}
        self.queue = collections.deque()
        self.retry_counts = {}
        self.attempt_counts = {}
        self.retry_delays = {}
        self.delays = self.retry_delays
        self.backoff_delays = self.retry_delays
        self.retry_history = {}
        self.delays_history = self.retry_history

    def add_job(self, job_id: str, data):
        self.jobs[job_id] = data
        self.data[job_id] = data
        self.queue.append(job_id)
        self.retry_counts[job_id] = 0
        self.attempt_counts[job_id] = 0
        self.retry_delays[job_id] = []

    def process_job(self, job_id: str, processor: collections.abc.Callable) -> bool:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        self.retry_counts[job_id] = 0
        self.attempt_counts[job_id] = 0
        self.retry_delays[job_id] = []
        for attempt in range(4):
            self.attempt_counts[job_id] = attempt + 1
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.retry_counts[job_id] += 1
                    self.retry_delays[job_id].append(delay)
                else:
                    return False