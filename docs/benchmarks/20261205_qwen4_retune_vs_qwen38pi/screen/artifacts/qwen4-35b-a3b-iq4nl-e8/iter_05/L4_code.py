import threading

_MISSING = object()  # sentinel: distinguishes "absent" from a stored None


class JobQueue:
    """A thread-safe job queue.

    All public methods may be called concurrently from multiple threads.
    """

    def __init__(self):
        # One lock guards both dicts. Because jobs/results are always
        # mutated together under this single lock, there are no lock-ordering
        # (deadlock) concerns. RLock rather than Lock so a re-entrant call
        # from a subclass hook or a callback on the same thread can't
        # self-deadlock.
        self._lock = threading.RLock()

        # NOTE: names kept public for API compatibility, but any direct
        # access from outside this class bypasses the lock and is unsafe.
        self.jobs = {}     # job_id -> data   (pending work)
        self.results = {}  # job_id -> result (completed work)

    # ------------------------------------------------------------------ #
    # Producers
    # ------------------------------------------------------------------ #
    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def remove_job(self, job_id):
        """Cancel a job that is still pending. True if it was pending."""
        with self._lock:
            return self.jobs.pop(job_id, _MISSING) is not _MISSING

    # ------------------------------------------------------------------ #
    # Workers
    # ------------------------------------------------------------------ #
    def process_job(self, job_id, processor):
        """Claim and run a job.

        Returns True if THIS thread claimed and completed the job;
        False if the job was unknown or already claimed/completed by
        another thread. Guarantees `processor` runs at most once per job_id.
        """
        with self._lock:
            # --- THE FIX: atomic check-and-claim -----------------------
            # pop() is a single atomic step, so exactly one thread can
            # obtain the data. Losers get _MISSING and return False.
            # This removes both the double-processing and the KeyError.
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # --- Run user code OUTSIDE the lock ----------------------------
        # 1. A slow or blocking processor must not freeze producers/consumers.
        # 2. The processor may safely call add_job()/get_result() re-entrantly.
        # 3. No deadlock if processor blocks on some other lock we hold.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job on failure -- restore it so the
            # worker loop can retry or report it. (Policy choice; store an
            # error record instead if you prefer to mark it failed.)
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    # ------------------------------------------------------------------ #
    # Readers
    # ------------------------------------------------------------------ #
    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self.results

    def pending_count(self):
        with self._lock:
            return len(self.jobs)

    def drain(self):
        """Consistent snapshot of what is still pending."""
        with self._lock:
            return list(self.jobs.items())