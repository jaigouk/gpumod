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
        # Atomically claim the job under the lock — only ONE thread can
        # take a job out, so duplicate processing is impossible.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor OUTSIDE the lock so different jobs can be
        # processed concurrently by different threads.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried, then re-raise.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Atomically store the result.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)