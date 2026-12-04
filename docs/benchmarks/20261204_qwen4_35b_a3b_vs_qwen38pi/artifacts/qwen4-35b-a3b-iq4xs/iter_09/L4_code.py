import threading

_MISSING = object()  # sentinel: distinguishes "absent" from a legit None value


class JobQueue:
    """Thread-safe job queue.

    Guarantees
    ----------
    * Every read and mutation of internal state happens under ``self._lock``,
      so no thread ever observes a half-updated queue.
    * A job is *claimed* atomically (check + pop in a single critical
      section), so exactly one thread ever processes a given ``job_id``.
    * The user-supplied ``processor`` runs *outside* the lock, so a slow job
      never blocks other threads from queueing or completing work.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()   # plain Lock: we never nest

    # ------------------------------------------------------------------ add
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
            # If this id was already completed, drop the stale result so
            # get_result() cannot report the outcome of a previous run.
            self._results.pop(job_id, None)
        return job_id

    # ------------------------------------------------------------- process
    def process_job(self, job_id, processor):
        # ---- critical section 1: atomically CLAIM the job ----------------
        # dict.pop() is a single operation under the lock, so exactly one
        # caller can ever win the claim for a given job_id.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False        # never queued, or already claimed
                                    # (by us) by another thread

        # ---- lock NOT held: run potentially slow / blocking user code ----
        try:
            result = processor(data)
        except BaseException:
            # Re-queue so the job isn't silently lost; mirrors the old
            # behaviour where a raising processor left it in self.jobs.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # ---- critical section 2: publish the result ---------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ----------------------------------------------------------- accessors
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def snapshot_jobs(self):
        with self._lock:
            return dict(self._jobs)

    def snapshot_results(self):
        with self._lock:
            return dict(self._results)

    def __len__(self):
        with self._lock:
            return len(self._jobs)