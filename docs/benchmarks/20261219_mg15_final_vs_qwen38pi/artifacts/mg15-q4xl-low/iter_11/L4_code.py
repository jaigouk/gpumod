import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job under lock.
        # This prevents multiple threads from processing the same job_id,
        # and prevents a check-then-act race between `in` check and `del`.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to avoid blocking other threads
        # and to avoid holding the lock during arbitrary user code.
        result = processor(data)

        # Store result under lock for thread-safe visibility.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)