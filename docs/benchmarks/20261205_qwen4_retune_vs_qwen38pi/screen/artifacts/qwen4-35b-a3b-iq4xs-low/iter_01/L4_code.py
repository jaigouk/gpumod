import threading


class JobQueue:
    """A thread-safe job queue.

    All public methods are safe to call concurrently from multiple threads.
    Each job is guaranteed to be claimed (and therefore processed) by at most
    one thread.
    """

    def __init__(self):
        # RLock, not Lock: a `processor` callback may legitimately call back
        # into the queue (e.g. add_job / get_result) from the same thread.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> data
        self._results = {}   # job_id -> result
        self._errors = {}    # job_id -> exception (optional)

    # ------------------------------------------------------------------ #
    # Producers
    # ------------------------------------------------------------------ #
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
            return job_id

    # ------------------------------------------------------------------ #
    # Workers
    # ------------------------------------------------------------------ #
    def process_job(self, job_id, processor):
        """Atomically claim and process a job.

        Returns True if this thread claimed and processed the job,
        False if the job was unknown or already claimed by another thread.
        """
        with self._lock:
            # Atomic claim: pop() either returns the data or raises KeyError.
            # This removes the check-then-act race entirely.
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        # The processor runs OUTSIDE the lock so slow/user-defined work
        # doesn't block producers or other workers. The claim above is what
        # guarantees single processing, not holding the lock during the call.
        try:
            result = processor(data)
        except BaseException as exc:
            with self._lock:
                self._errors[job_id] = exc
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ #
    # Consumers
    # ------------------------------------------------------------------ #
    def get_result(self, job_id):
        """Returns the result, or None if not (yet) available."""
        with self._lock:
            return self._results.get(job_id)

    def get_error(self, job_id):
        with self._lock:
            return self._errors.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    # ------------------------------------------------------------------ #
    # Bulk / snapshot operations
    # ------------------------------------------------------------------ #
    def take_all_jobs(self):
        """Atomically drain the queue, returning a list of (job_id, data)."""
        with self._lock:
            items = list(self._jobs.items())
            self._jobs.clear()
            return items

    def snapshot_results(self):
        with self._lock:
            return dict(self._results)

    def clear(self):
        with self._lock:
            self._jobs.clear()
            self._results.clear()
            self._errors.clear()