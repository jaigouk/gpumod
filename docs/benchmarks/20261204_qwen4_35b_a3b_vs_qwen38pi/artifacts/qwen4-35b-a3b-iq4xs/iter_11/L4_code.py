import threading

_MISSING = object()  # sentinel, distinct from any legitimate job data


class JobQueue:
    """Thread-safe job queue.

    All reads and writes of ``self.jobs`` / ``self.results`` are guarded by
    ``self._lock``.  The user-supplied ``processor`` callable is NEVER invoked
    while the lock is held, so workers still execute in parallel.
    """

    def __init__(self):
        # A single lock guards both dicts. Using one lock (rather than two)
        # avoids lock-ordering deadlocks between jobs and results.
        self._lock = threading.Lock()
        self.jobs = {}      # pending: job_id -> data
        self.results = {}   # done:    job_id -> result

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically CLAIM the job. `pop` under the lock is a single
        #    indivisible operation, so exactly one thread can win. No
        #    separate membership check => no TOCTOU, no duplicate work,
        #    no KeyError from a double delete.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # 2. Run the processor OUTSIDE the lock so other threads are not
        #    blocked while potentially slow work happens.
        try:
            result = processor(data)
        except Exception:
            # Don't silently drop the job if the processor fails:
            # put it back so it can be retried, then propagate.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- convenience helpers -------------------------------------------

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def has_result(self, job_id):
        # Distinguishes "result is None" from "no result yet".
        with self._lock:
            return job_id in self.results

    def pending_jobs(self):
        # Return a snapshot, not the live dict, so callers can't iterate
        # over it while another thread mutates it (RuntimeError).
        with self._lock:
            return list(self.jobs)