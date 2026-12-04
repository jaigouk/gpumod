import threading

# Distinguishes "no such job / no result yet" from a legitimately stored None.
_MISSING = object()


class JobQueue:
    """Thread-safe job queue.

    jobs and results are guarded by self._lock and must never be touched
    outside a `with self._lock:` block.
    """

    def __init__(self):
        # RLock so a subclass that calls another locking method from
        # inside a critical section won't deadlock itself.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically CLAIM the job -----------------
        # pop() is the whole fix: the check and the removal happen as one
        # atomic step, so exactly one thread can win the job.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            # Either the job never existed, or another thread already
            # claimed it. Not an error — just not our job.
            return False

        # --- Lock deliberately NOT held here ----------------------------
        # `processor` is arbitrary user code: it may be slow, and it may
        # call add_job()/get_result() re-entrantly. Holding the lock here
        # would serialize all processing and risk deadlock.
        result = processor(data)

        # --- Critical section 2: publish the result ---------------------
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)