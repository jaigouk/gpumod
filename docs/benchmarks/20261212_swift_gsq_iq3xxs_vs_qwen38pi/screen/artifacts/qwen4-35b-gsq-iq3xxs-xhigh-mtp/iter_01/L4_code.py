import threading


class JobQueue:
    """Thread-safe FIFO-ish job queue.

    A single Lock guards both `_jobs` and `_results`. The lock is never held
    while user code (the processor) runs, so jobs may be processed concurrently.
    """

    def __init__(self):
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> result
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Phase 1: atomically claim the job -------------------------
        # `pop` is a single operation under the lock, so exactly one caller
        # can ever own a given job_id. No check-then-act window exists.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # --- Phase 2: run the processor with NO lock held --------------
        try:
            result = processor(data)
        except Exception:
            # Preserve the original semantics: a failed processor leaves the
            # job in the queue so it can be retried.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- Phase 3: publish the result -------------------------------
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # Convenience helpers, also locked
    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)