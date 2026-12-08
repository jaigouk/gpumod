import threading


class JobQueue:
    """A thread-safe job queue.

    Concurrency contract
    ---------------------
    * A job is processed **at most once**. Claiming a job and removing it from
      the queue happen inside a single lock acquisition, so two workers racing
      on the same ``job_id`` can only ever have one winner; the others get
      ``False`` instead of doing duplicate work or crashing on ``del``.
    * ``_jobs`` and ``_results`` share **one** lock, so any reader that takes
      the lock sees a consistent view of both.
    * The user-supplied ``processor`` runs **without** the lock held. This keeps
      independent jobs parallel and means a processor that calls back into the
      queue (``add_job``, ``get_result``, ...) cannot deadlock.
    """

    def __init__(self):
        # RLock: a thread may re-enter these methods (e.g. from a processor
        # invoked by process_job) without self-deadlocking.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> data (not yet processed)
        self._results = {}   # job_id -> result

    # ---------------------------------------------------------------- producers

    def add_job(self, job_id, data):
        with self._lock:
            if job_id in self._jobs:
                raise ValueError(f"duplicate job id: {job_id!r}")
            self._jobs[job_id] = data
            return job_id

    # ----------------------------------------------------------------- workers

    def process_job(self, job_id, processor):
        """Process ``job_id`` exactly once. Returns False if the job was
        already claimed by another thread or never existed."""
        # --- Critical section #1: atomically CLAIM the job -------------------
        with self._lock:
            if job_id not in self._jobs:
                return False                  # never existed, or already taken
            data = self._jobs.pop(job_id)     # check + read + dequeue, together

        # Lock released here — the expensive work runs concurrently.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if the processor blew up; hand it back
            # so another worker can retry it. (Only if nobody re-added it.)
            with self._lock:
                if job_id not in self._jobs:
                    self._jobs[job_id] = data
            raise

        # --- Critical section #2: publish the result -------------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ----------------------------------------------------------------- readers

    def get_result(self, job_id):
        # A bare dict.get() is safe under the GIL, but locking makes the read
        # correct on free-threaded builds and gives a consistent snapshot.
        with self._lock:
            return self._results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def snapshot(self):
        """Consistent (jobs, results) view — impossible without the shared lock."""
        with self._lock:
            return dict(self._jobs), dict(self._results)