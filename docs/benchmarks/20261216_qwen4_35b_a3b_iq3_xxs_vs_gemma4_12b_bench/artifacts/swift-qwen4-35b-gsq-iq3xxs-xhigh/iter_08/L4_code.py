import threading


class JobQueue:
    """Thread-safe job queue.

    A single lock guards all access to the shared dicts. The critical fix is
    that claiming a job (membership check + removal) happens inside one
    critical section, so exactly one worker ever processes a given job_id.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: exactly one thread gets True for a given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the work outside the lock so other workers proceed concurrently.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job if the processor blows up.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_result(self, job_id):
        """Distinguishes 'not processed yet' from a legitimate None result."""
        with self._lock:
            return job_id in self.results

    def pending(self):
        with self._lock:
            return list(self.jobs)