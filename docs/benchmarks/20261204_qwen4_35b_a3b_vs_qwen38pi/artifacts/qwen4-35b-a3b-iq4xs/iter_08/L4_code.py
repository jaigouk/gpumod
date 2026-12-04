import threading

MISSING = object()  # sentinel: distinguishes "absent" from a real None result


class JobQueue:
    """A thread-safe job queue with exactly-once execution semantics.

    Guarantees
    ----------
    * All reads/writes of internal state are serialised by ``self._cond``'s lock.
    * A job runs in at most one worker: ``process_job`` *claims* the job by
      popping it out of ``_jobs`` while holding the lock, so the original
      check-then-act window cannot be interleaved.
    * User-supplied processors are never invoked while the lock is held, so a
      slow/blocking processor cannot stall producers or deadlock.
    """

    def __init__(self):
        # Condition wrapping an RLock: one lock protects _jobs/_results/_errors,
        # and the same object lets waiters sleep until a job finishes.
        # RLock (not Lock) so a processor may safely call back into the queue.
        self._cond = threading.Condition(threading.RLock())
        self._jobs = {}      # job_id -> data       (pending / unclaimed)
        self._results = {}   # job_id -> result     (completed successfully)
        self._errors = {}    # job_id -> exception  (processor raised)

    # ------------------------------------------------------------------ #
    # Producer side
    # ------------------------------------------------------------------ #
    def add_job(self, job_id, data):
        with self._cond:
            if (job_id in self._jobs or job_id in self._results
                    or job_id in self._errors):
                # Silently overwriting could destroy a job another thread is
                # about to claim. Fail loudly instead.
                raise ValueError(f"job_id already used: {job_id!r}")
            self._jobs[job_id] = data
            self._cond.notify_all()
        return job_id

    # ------------------------------------------------------------------ #
    # Worker side
    # ------------------------------------------------------------------ #
    def process_job(self, job_id, processor):
        """Claim and run ``job_id``.

        Returns True if THIS thread performed the work, False if the job was
        unknown or already claimed/completed by another thread.
        """
        with self._cond:
            # Atomic claim: only one thread can pop a given key.
            data = self._jobs.pop(job_id, MISSING)
            if data is MISSING:
                return False

        # ---- lock is NOT held here ----
        try:
            result = processor(data)
        except BaseException as exc:
            with self._cond:
                self._errors[job_id] = exc
                self._cond.notify_all()
            raise

        with self._cond:
            self._results[job_id] = result
            self._cond.notify_all()
        return True

    def claim_next(self):
        """Atomically take the next pending job (for worker pools).

        Returns (job_id, data) or None if the queue is empty.
        """
        with self._cond:
            if not self._jobs:
                return None
            job_id, data = next(iter(self._jobs.items()))
            del self._jobs[job_id]
            return job_id, data

    # ------------------------------------------------------------------ #
    # Consumer side
    # ------------------------------------------------------------------ #
    def get_result(self, job_id):
        with self._cond:
            return self._results.get(job_id)

    def has_result(self, job_id):
        with self._cond:
            return job_id in self._results

    def take_result(self, job_id):
        """Return the result once and remove it; MISSING if unavailable."""
        with self._cond:
            return self._results.pop(job_id, MISSING)

    def get_error(self, job_id):
        """The exception raised by the processor, if it failed."""
        with self._cond:
            return self._errors.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until the job finishes (success or failure).

        Returns True if it finished, False on timeout.
        """
        with self._cond:
            return self._cond.wait_for(
                lambda: job_id in self._results or job_id in self._errors,
                timeout,
            )

    def pending_count(self):
        with self._cond:
            return len(self._jobs)

    def snapshot(self):
        """Consistent copy of results (never expose the internal dict)."""
        with self._cond:
            return dict(self._results)