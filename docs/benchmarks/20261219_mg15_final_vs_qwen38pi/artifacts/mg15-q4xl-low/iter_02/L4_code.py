import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Protects all accesses to self.jobs and self.results
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check-and-remove: only one thread can claim a job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Do the (potentially slow) work WITHOUT holding the lock,
        # so other threads can add/process other jobs concurrently.
        try:
            result = processor(data)
        except Exception:
            # Processor failed: put the job back so it can be retried.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)