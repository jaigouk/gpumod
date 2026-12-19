import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants
    ----------
    * ``_jobs`` and ``_results`` are only touched while ``_lock`` is held.
    * A job is *claimed* by exactly one worker: the existence check and the
      removal happen in a single atomic critical section.
    * ``processor`` is never invoked with the lock held, so slow or blocking
      processors cannot stall other threads.
    """

    def __init__(self):
        self._lock = threading.Lock()          # guards both dicts
        self._jobs = {}                        # job_id -> pending data
        self._results = {}                     # job_id -> result
        self._completed = threading.Condition(self._lock)  # woken on each result

    # ------------------------------------------------------------------
    # Producer side
    # ------------------------------------------------------------------
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------
    def process_job(self, job_id, processor):
        # 1) Atomically claim the job. `pop` under the lock guarantees that
        #    only one thread can ever win, and that it also removes the entry
        #    -> no KeyError, no duplicate processing.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2) Run the processor OUTSIDE the lock (this is the expensive part).
        #    If it fails, hand the job back so it isn't silently dropped.
        try:
            result = processor(data)
        except Exception:
            with self._lock:
                self._jobs[job_id] = data
                self._completed.notify_all()
            raise

        # 3) Publish the result under the lock and wake any waiters.
        with self._lock:
            self._results[job_id] = result
            self._completed.notify_all()
        return True

    # ------------------------------------------------------------------
    # Consumer side
    # ------------------------------------------------------------------
    def get_result(self, job_id):
        """Return the result, or None if it is not available yet."""
        with self._lock:
            return self._results.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until a result exists. Returns the result or None on timeout."""
        deadline = None
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            if timeout is not None:
                import time
                deadline = time.monotonic() + timeout

            while True:
                if job_id in self._results:
                    return self._results[job_id]
                # Job is gone from _jobs and has no result -> it will never appear.
                if job_id not in self._jobs:
                    return None
                if deadline is None:
                    self._completed.wait()
                elif not self._completed.wait(max(0.0, deadline - time.monotonic())):
                    return None

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def process_all(self, processor):
        """Drain every queued job. Returns {job_id: (ok, result_or_error)}."""
        outcomes = {}
        while True:
            with self._lock:
                if not self._jobs:
                    break
                job_id, data = self._jobs.popitem()
            try:
                result = processor(data)
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id] = data
                outcomes[job_id] = (False, exc)
                continue
            with self._lock:
                self._results[job_id] = result
                self._completed.notify_all()
            outcomes[job_id] = (True, result)
        return outcomes