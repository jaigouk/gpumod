import threading

_MISSING = object()          # sentinel: distinguishes "no such job" from "job data is None"


class JobQueue:
    """Thread-safe job queue.

    One lock guards `jobs` and `results`. The processor callback runs
    *outside* the lock so a slow processor doesn't serialize the whole queue.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: exactly one thread's pop() succeeds.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
        if data is _MISSING:
            return False

        try:
            result = processor(data)      # no lock held -> other threads stay free
        except BaseException:
            # Requeue so the job isn't silently lost; matches the original
            # behaviour where a raising processor left it in the queue.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def snapshot(self):
        """Consistent view of both dicts (they're mutated together)."""
        with self._lock:
            return dict(self.jobs), dict(self.results)