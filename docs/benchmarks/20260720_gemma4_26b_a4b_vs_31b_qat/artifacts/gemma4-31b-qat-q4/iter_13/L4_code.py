import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to ensure atomic access to the shared dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically "claim" the job by removing it from the queue immediately.
        # This prevents other threads from processing the same job.
        with self._lock:
            data = self.jobs.pop(job_id, None)

        if data is None:
            return False

        # 2. Perform the processing OUTSIDE the lock.
        # This allows other threads to add/process other jobs concurrently.
        result = processor(data)

        # 3. Atomically save the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)