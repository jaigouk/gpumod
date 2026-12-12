import threading


class JobQueue:
    """Thread-safe single-consumption job queue.

    All state is guarded by a single mutex. The lock is never held while
    user-supplied code runs, so a slow processor cannot block the queue.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job. Only the thread whose pop succeeds
        # processes it; all other callers get False. This removes both the
        # duplicate-work race and the KeyError on the second `del`.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run user code outside the lock: no deadlock risk, no blocking
        # of add_job / get_result during a long computation.
        try:
            result = processor(data)
        except Exception:
            # Don't lose the job on failure; make it retryable.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)