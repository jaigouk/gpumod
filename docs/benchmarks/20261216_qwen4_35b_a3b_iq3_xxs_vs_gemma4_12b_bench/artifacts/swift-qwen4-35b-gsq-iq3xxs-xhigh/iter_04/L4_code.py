import threading


class JobQueue:
    """Thread-safe in-memory job queue.

    `jobs` and `results` are guarded by `self._lock`; touching them directly
    (bypassing the methods here) is unsafe. The user-supplied `processor` runs
    outside the lock so long jobs don't block the queue and re-entrant calls
    into the queue can't deadlock.
    """

    _MISSING = object()  # sentinel: distinguishes "no job" from a falsy payload

    def __init__(self):
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            # Atomic claim: exactly one thread gets the job, the rest see it gone.
            data = self.jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if processing blows up.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending(self):
        with self._lock:
            return list(self.jobs)