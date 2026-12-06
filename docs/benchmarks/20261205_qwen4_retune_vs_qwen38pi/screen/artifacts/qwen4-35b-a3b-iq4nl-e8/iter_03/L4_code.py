import threading


class JobQueue:
    """Thread-safe job queue.

    Concurrency model
    -----------------
    * One re-entrant lock guards every read and write of the internal state.
    * The user-supplied ``processor`` callback is invoked with NO lock held.
      Holding a lock across arbitrary callback code would serialise unrelated
      jobs and deadlock if the callback re-entered the queue.
    * Atomicity comes from *claiming* a job with a single ``dict.pop`` under
      the lock, rather than the racy ``check -> work -> delete`` pattern.
    """

    _MISSING = object()  # distinguishes "no result" from a stored None

    def __init__(self):
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Execute the job with `job_id`. Returns True if this thread claimed it."""
        # 1. Atomically claim the job. Only one thread can ever pop a given
        #    id, so a job is processed exactly once and the delete can never
        #    raise KeyError.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2. Run potentially slow / re-entrant user code with no lock held.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job if the processor blows up.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id, default=None):
        with self._lock:
            return self._results.get(job_id, default)

    def pending_jobs(self):
        """Snapshot of queued job ids (safe to iterate outside the lock)."""
        with self._lock:
            return list(self._jobs)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def clear(self):
        with self._lock:
            self._jobs.clear()
            self._results.clear()