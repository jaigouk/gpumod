import threading
import time


class JobQueue:
    """Thread-safe job queue.

    All shared state is guarded by one mutex (a Condition, so callers can
    wait for results).  The processor callback runs OUTSIDE the lock, so
    slow jobs execute concurrently and a processor that calls back into the
    queue cannot deadlock.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._cond = threading.Condition()

    # ---------------- producer ----------------

    def add_job(self, job_id, data):
        with self._cond:
            self._jobs[job_id] = data
        return job_id

    # ---------------- worker ----------------

    def process_job(self, job_id, processor):
        # Atomic claim: exactly one thread can win the pop.
        with self._cond:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        try:
            result = processor(data)          # no lock held here
        except Exception:
            # put the job back so it can be retried, then propagate
            with self._cond:
                self._jobs[job_id] = data
                self._cond.notify_all()
            raise

        with self._cond:
            self._results[job_id] = result
            self._cond.notify_all()
        return True

    # ---------------- consumer ----------------

    def get_result(self, job_id):
        with self._cond:
            return self._results.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until a result exists (or `timeout` seconds elapse)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while job_id not in self._results:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            return self._results[job_id]

    def pending(self):
        with self._cond:
            return len(self._jobs)