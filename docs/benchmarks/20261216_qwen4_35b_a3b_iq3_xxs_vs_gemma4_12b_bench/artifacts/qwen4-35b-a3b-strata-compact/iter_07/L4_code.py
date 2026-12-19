import threading


class JobQueue:
    """A thread-safe job queue.

    Every mutation of the internal state is guarded by a single lock.  The
    (potentially slow, user-supplied) processor is invoked *outside* the lock
    so that a long-running job does not block other jobs.
    """

    def __init__(self):
        self._jobs = {}       # job_id -> payload waiting to be processed
        self._results = {}    # job_id -> completed result
        self._lock = threading.Lock()   # guards _jobs and _results together

    def add_job(self, job_id, data):
        """Enqueue a job. Overwrites any pending job with the same id."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and run `job_id`.

        Returns True if this call was the one that claimed and processed the
        job, False if the job is unknown or was already claimed by another
        thread.
        """
        # ---- Critical section 1: atomically CLAIM the job -----------------
        # `pop` performs the existence check and the removal in a single
        # step while holding the lock, so exactly one thread can win.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # ---- Outside the lock: run user code -------------------------------
        # Deliberately NOT inside the lock: `processor` can take arbitrary
        # time, and holding the lock here would serialize all job processing.
        result = processor(data)

        # ---- Critical section 2: publish the result -----------------------
        with self._lock:
            self._results[job_id] = result

        return True

    def get_result(self, job_id):
        """Return the result of a completed job, or None if not finished."""
        with self._lock:
            return self._results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)