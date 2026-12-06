import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants, all maintained while holding `self._lock`:
      * every read and write of `jobs` / `results` is done under the lock
      * a given job_id is owned by exactly one worker at a time

    User-supplied `processor` callables are ALWAYS invoked with the lock
    released.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}      # job_id -> payload (queued, not yet claimed)
        self.results = {}   # job_id -> result   (completed)

    # ----------------------------------------------------------------- public

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        claimed, data = self._claim(job_id)
        if not claimed:
            # Job never existed, or another thread already claimed it.
            return False

        # Arbitrary, potentially slow user code -- run it unlocked so that
        # (a) many jobs can be processed in parallel, and
        # (b) a slow processor cannot block add_job() / get_result().
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # -------------------------------------------------------------- internal

    def _claim(self, job_id):
        """Atomically check-and-remove a job.

        Returns (True, payload) if this caller is now the sole owner,
        otherwise (False, None).
        """
        with self._lock:
            if job_id not in self.jobs:
                return False, None
            return True, self.jobs.pop(job_id)