import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both shared dictionaries.
        # Use RLock if re-entrant access is ever needed, Lock is sufficient here.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check for and claim the job.
        # Popping under the lock ensures only one thread can process a job_id,
        # even if process_job is called concurrently for the same id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock: processor() may be slow and should not
        # block add_job / get_result / other process_job calls.
        try:
            result = processor(data)
        except Exception:
            # Optionally, put the job back on failure. Comment out if
            # jobs should be discarded on processor failure.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)