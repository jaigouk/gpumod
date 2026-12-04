import threading


class JobQueue:
    """Thread-safe job queue.

    All reads and writes of `jobs` and `results` are serialised by
    `self._lock`, so no other thread can ever observe the dictionaries
    mid-mutation, and a job can only ever be claimed by one thread.
    """

    def __init__(self):
        # RLock so a thread may re-enter safely (e.g. a processor that
        # calls add_job/get_result on the same queue) without deadlocking.
        self._lock = threading.RLock()
        self.jobs = {}      # job_id -> pending data
        self.results = {}   # job_id -> completed result

    # ------------------------------------------------------------------
    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------
    def process_job(self, job_id, processor):
        """Claim and process a job. Returns True if this thread processed it.

        Exactly one of N threads calling this concurrently with the same
        job_id gets True; the rest get False.
        """
        # --- ATOMIC CLAIM -------------------------------------------------
        # `pop` performs the membership test and the removal in a single
        # critical section. This kills both races:
        #   * only one thread can obtain the data (no duplicate processing,
        #     no clobbered results)
        #   * the later store can never raise KeyError
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # --- PROCESS OUTSIDE THE LOCK ------------------------------------
        # The lock is deliberately NOT held here: the processor may be slow,
        # and holding the lock would (a) serialise all processing and
        # (b) deadlock if the processor re-enters the queue.
        try:
            result = processor(data)
        except Exception:
            # Job was already claimed; don't silently swallow the failure.
            # Re-queue it so the work isn't lost, then propagate.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # --- PUBLISH RESULT ----------------------------------------------
        with self._lock:
            self.results[job_id] = result

        return True

    # ------------------------------------------------------------------
    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # ------------------------------------------------------------------
    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def get_job(self, job_id):
        """Snapshot copy of a pending job's data (safe against mutation)."""
        with self._lock:
            data = self.jobs.get(job_id)
            return dict(data) if isinstance(data, dict) else data

    def pending_count(self):
        with self._lock:
            return len(self.jobs)