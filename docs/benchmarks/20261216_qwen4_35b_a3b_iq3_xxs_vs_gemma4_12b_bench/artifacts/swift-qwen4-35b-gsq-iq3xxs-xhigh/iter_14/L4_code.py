import threading


class JobQueue:
    """Thread-safe single-shot job queue.

    `jobs` and `results` must only be touched through these methods;
    mutating them directly bypasses the lock.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Atomic claim: only the thread that pops the job may process it.
            # A concurrent worker gets _MISSING and bails out.
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Processor runs without the lock held: it's the only thread for this
        # job, so no duplicate work; and it stays free to call back into the
        # queue without deadlocking.
        result = processor(data)

        with self.lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

    def pending(self):
        with self.lock:
            return list(self.jobs)