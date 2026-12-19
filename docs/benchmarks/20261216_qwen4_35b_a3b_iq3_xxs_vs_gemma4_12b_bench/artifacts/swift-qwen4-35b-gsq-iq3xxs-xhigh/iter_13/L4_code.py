import threading


class JobQueue:
    """Thread-safe in-memory job queue.

    `_lock` guards both `_jobs` and `_results`. Every access to shared
    state (including check-then-act sequences) happens under the lock.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically *claim* the job: pop() under the lock means exactly one
        # thread can win the check-then-remove race.
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        # Run the processor OUTSIDE the lock so a slow/blocking job doesn't
        # serialize the whole queue (and can't deadlock on re-entry).
        result = processor(data)

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)