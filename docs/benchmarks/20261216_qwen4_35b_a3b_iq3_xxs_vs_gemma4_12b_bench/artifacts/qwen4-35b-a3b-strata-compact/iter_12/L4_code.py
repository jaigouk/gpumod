import threading

_MISSING = object()  # sentinel: distinguishes "absent" from a legitimate None payload


class JobQueue:
    """Thread-safe job queue.

    Invariants (all maintained under self._lock):
      - self.jobs    maps job_id -> payload for jobs that are queued or in flight.
      - self.results maps job_id -> result for completed jobs.
      - Exactly one thread may own a given job_id at a time.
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
        # ---- Phase 1: atomic claim (under the lock) ----
        # pop() removes and returns in one atomic step, so exactly one
        # thread can win the claim. Everyone else sees it already gone.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False  # missing, or already owned by another thread

        # ---- Phase 2: the actual work (NO lock held) ----
        # Jobs now genuinely run concurrently. Locking here would
        # serialize all processing and defeat the purpose of the queue.
        try:
            result = processor(data)
        except Exception:
            # Job is off the queue but never completed; propagate so the
            # caller knows rather than silently returning False.
            raise

        # ---- Phase 3: atomic publish (under the lock) ----
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Locking is cheap here and makes the read authoritative
        # (also required on free-threaded builds of Python).
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        with self._lock:
            return len(self.jobs)