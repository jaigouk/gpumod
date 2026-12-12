import threading

_MISSING = object()  # sentinel: distinguishes "absent" from a legitimate None payload


class JobQueue:
    """Thread-safe job queue with at-most-once processing per job_id.

    A single Condition guards all shared state. The processor callback is
    always invoked with NO lock held, so (a) jobs run concurrently and
    (b) a processor may safely call add_job()/get_result() without deadlocking.
    """

    def __init__(self):
        self._cond = threading.Condition(threading.Lock())
        self._jobs = {}        # job_id -> payload (pending)
        self._results = {}     # job_id -> result
        self._errors = {}      # job_id -> exception
        self._in_flight = {}   # job_id -> thread name (diagnostics only)

    # ---------------- producer side ----------------

    def add_job(self, job_id, data):
        """Queue a job. Returns the job_id."""
        with self._cond:
            self._jobs[job_id] = data
        return job_id

    # ---------------- worker side ----------------

    def process_job(self, job_id, processor):
        """Claim and process a job.

        Returns True if this thread won the claim and processed it,
        False if the job was absent, already processed, or already being
        processed by another thread. Never raises KeyError; processor
        exceptions propagate after the failure is recorded.
        """
        with self._cond:
            # Atomic claim: exactly one caller can ever obtain the data.
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False
            self._in_flight[job_id] = threading.current_thread().name

        try:
            result = processor(data)          # lock NOT held here
        except BaseException as exc:
            with self._cond:
                del self._in_flight[job_id]
                self._errors[job_id] = exc
                self._cond.notify_all()
            raise

        with self._cond:
            del self._in_flight[job_id]
            self._results[job_id] = result
            self._cond.notify_all()           # wake any wait_for_result() callers
        return True

    # ---------------- consumer side ----------------

    def get_result(self, job_id, default=None):
        """Non-blocking result lookup. Locking is required for correctness
        even though CPython dict reads are atomic under the GIL."""
        with self._cond:
            return self._results.get(job_id, default)

    def get_error(self, job_id):
        with self._cond:
            return self._errors.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until a result or error exists. Raises TimeoutError."""
        with self._cond:
            if job_id in self._results or job_id in self._errors:
                return self._results.get(job_id)
            if not self._cond.wait_for(
                lambda: job_id in self._results or job_id in self._errors,
                timeout=timeout,
            ):
                raise TimeoutError(f"no result for job {job_id!r} within {timeout}s")
            return self._results.get(job_id)

    # ---------------- introspection ----------------

    def pending_count(self):
        with self._cond:
            return len(self._jobs)

    def in_flight(self):
        with self._cond:
            return dict(self._in_flight)