import threading


class JobQueue:
    """Thread-safe job queue.

    Guarantees
    ----------
    * Every queued job is processed *at most once*, even if several threads
      call process_job() with the same job_id concurrently.
    * No check-then-act / lost-update races between add_job(), process_job()
      and get_result().
    * User-supplied processors run outside the lock, so they may be slow and
      may even call back into the queue without deadlocking.
    """

    def __init__(self):
        # RLock (reentrant) so a locked public method can safely call another
        # public method on the same instance.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> pending payload
        self._results = {}   # job_id -> completed result

    # ------------------------------------------------------------------
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------
    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically CLAIM the job --------------
        # The membership test and the removal happen under a single lock
        # acquisition, so the check and the use can no longer be separated.
        # Only the thread that wins the `pop` proceeds; every other thread
        # sees the job gone and returns False.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)   # claim == remove from pending

        # --- Outside the lock: run user code ---------------------------
        # Holding the lock here would serialise *every* job and would
        # deadlock outright if `processor` re-entered the queue.
        try:
            result = processor(data)
        except Exception:
            # Preserve original semantics: a job whose processor raised
            # stays queued and can be retried.  (Remove this block if you'd
            # rather drop failed jobs.)
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- Critical section 2: publish the result --------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # --- optional helpers ---------------------------------------------
    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)