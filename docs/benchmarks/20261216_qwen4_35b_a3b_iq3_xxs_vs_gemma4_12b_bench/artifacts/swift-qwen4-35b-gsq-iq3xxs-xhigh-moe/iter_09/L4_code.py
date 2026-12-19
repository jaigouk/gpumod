import threading


class JobQueue:
    """Thread-safe job queue.

    All shared state is guarded by a single lock. The lock is held only for
    dict mutations, never across the user-supplied `processor`, so jobs can
    still be processed concurrently by many threads.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Claim the job atomically: pop() is a single check-and-remove,
        # so exactly one caller can win any given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Lock released here: long work runs without blocking other jobs.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)