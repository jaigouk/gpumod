import threading
import time


class JobQueue:
    """
    A thread-safe job queue.

    Concurrency invariants:
      1. `self._jobs` and `self._results` are only ever touched while
         `self._lock` is held.
      2. A job is *claimed* atomically (dict.pop under the lock), so exactly one
         worker can ever process a given job_id -- no duplicate work, no KeyError.
      3. The user-supplied `processor` is invoked with NO lock held, so slow or
         re-entrant callbacks can never block or deadlock the queue.
      4. Results are published under the lock and any waiters are notified, so
         readers see a fully-consistent state.
    """

    def __init__(self):
        self._jobs = {}      # job_id -> data (pending work)
        self._results = {}   # job_id -> result
        # RLock, not Lock: makes re-entrant internal calls from the same thread
        # safe. The important property is that `processor` is never called
        # while we hold the lock.
        self._lock = threading.RLock()
        # Signalled whenever the job set or the result set changes.
        self._changed = threading.Condition(self._lock)

    # ------------------------------------------------------------------
    # Producer side
    # ------------------------------------------------------------------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
            self._changed.notify_all()
        return job_id

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------

    def process_job(self, job_id, processor):
        """
        Claim `job_id` and run `processor(data)` on its payload.

        Returns True  if THIS call claimed and processed the job.
        Returns False if the job is unknown or was already claimed by
                     another worker.
        """
        # (1) ATOMIC CLAIM. pop() removes the entry and hands us the payload in
        #     a single indivisible step. Exactly one thread's pop succeeds, so
        #     exactly one thread owns the job. This kills both the TOCTOU check
        #     and the duplicate-deletion KeyError in one move.
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        # (2) Run user code OUTSIDE the lock. No serialization of expensive work,
        #     no deadlock if the callback calls back into the queue.
        try:
            result = processor(data)
        except Exception:
            # The job was already removed, so put it back rather than silently
            # losing it. (For bounded retries, add an attempt counter and drop
            # the job after N failures.) The exception is re-raised so the
            # caller can log / retry / dead-letter it.
            with self._lock:
                self._jobs[job_id] = data
                self._changed.notify_all()
            raise

        # (3) PUBLISH the result under the lock and wake up waiters.
        with self._lock:
            self._results[job_id] = result
            self._changed.notify_all()
        return True

    # ------------------------------------------------------------------
    # Consumer side
    # ------------------------------------------------------------------

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def results_snapshot(self):
        """Consistent copy -- safe to iterate, unlike the live dict."""
        with self._lock:
            return dict(self._results)

    def wait_for_result(self, job_id, timeout=None):
        """
        Block until a result for `job_id` is published.
        Returns the result, or None if `timeout` elapsed first.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while job_id not in self._results:
                if deadline is None:
                    self._changed.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._changed.wait(remaining)
            return self._results[job_id]