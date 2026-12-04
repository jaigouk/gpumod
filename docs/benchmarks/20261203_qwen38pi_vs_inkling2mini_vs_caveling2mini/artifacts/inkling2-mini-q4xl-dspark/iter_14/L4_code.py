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
        # Atomically claim the job — only one thread wins this.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            # Run the processor OUTSIDE the lock so unrelated jobs
            # can still be processed in parallel.
            result = processor(data)
        except Exception:
            # Re-queue so the job isn't lost if processing fails.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)