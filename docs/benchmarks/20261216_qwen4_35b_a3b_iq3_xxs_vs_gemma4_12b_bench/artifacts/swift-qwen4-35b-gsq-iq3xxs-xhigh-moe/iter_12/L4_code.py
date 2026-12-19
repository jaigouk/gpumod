import threading


class JobQueue:
    """Thread-safe job queue.

    All shared state is guarded by a single lock. `process_job` uses
    `pop()` to *claim* a job atomically, so exactly one thread can ever
    process a given job_id.
    """

    def __init__(self):
        # RLock: safe if a subclass/method calls another locked method.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> result

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            # Atomic claim: only the thread whose pop() succeeds proceeds.
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Processor runs OUTSIDE the lock so slow work doesn't block
        # add_job / get_result / other workers.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def snapshot(self):
        """Consistent view of both dicts (never a torn state)."""
        with self._lock:
            return dict(self._jobs), dict(self._results)