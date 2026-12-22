import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both dicts
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check-and-remove the job.
        # Only one thread can successfully claim it.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to allow parallelism
        # and avoid blocking other threads on user code.
        try:
            result = processor(data)
        except Exception:
            # Put the job back if processing failed, so it can be retried
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)