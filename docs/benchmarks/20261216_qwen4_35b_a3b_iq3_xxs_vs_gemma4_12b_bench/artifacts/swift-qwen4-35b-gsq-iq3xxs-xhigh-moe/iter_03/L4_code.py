import threading


class JobQueue:
    """Thread-safe single-consumption job queue.

    Guarantees:
      * A job is handed to at most one worker (exactly-once dispatch).
      * Reads/writes of `jobs` and `results` never interleave.
      * The `processor` callback runs without holding the lock.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Plain Lock is enough: no method re-enters another locked section.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Return True if this thread claimed and processed the job."""
        # Atomic claim: pop under the lock so only one thread can win.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Heavy work outside the lock — other threads keep queueing/reading.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        with self._lock:
            return len(self.jobs)