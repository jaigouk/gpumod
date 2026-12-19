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
        # Atomically check for and claim the job. Only one
        # thread can pop it; concurrent callers return False.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other jobs can run in parallel.
        try:
            result = processor(data)
        except Exception:
            with self._lock:
                # Restore the job if it was not re-added, preserving
                # the original behaviour on processor failure.
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)