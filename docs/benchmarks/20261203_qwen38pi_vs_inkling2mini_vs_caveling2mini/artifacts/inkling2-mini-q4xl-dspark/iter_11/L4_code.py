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
        # Atomically claim the job: remove it under the lock.
        # This eliminates the check-then-act race — a job can only
        # be claimed by one thread.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor outside the lock so other threads aren't blocked.
        try:
            result = processor(data)
        except Exception:
            # Re-enqueue so a failed job isn't silently lost.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Publish the result atomically.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)