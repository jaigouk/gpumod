"""Thread-safe job queue."""

import threading
import time

_MISSING = object()  # distinguishes "no result" from a stored ``None``


class JobQueue:
    """A thread-safe, single-pass job queue.

    Guarantees
    ----------
    * Every public method is safe to call from any number of threads.
    * A job runs **at most once**: it is *claimed* atomically, so N threads
      calling ``process_job`` with the same id yield exactly one ``True`` and
      N-1 ``False`` — never a double run, never a ``KeyError``.
    * ``processor`` is never invoked while an internal lock is held, so a slow
      or re-entrant processor cannot block or deadlock the queue.
    * The two locks are never held simultaneously, so there is no
      lock-ordering deadlock.
    """

    def __init__(self):
        # ---- state guarded by _jobs_lock -------------------------------
        self._jobs_lock = threading.Lock()
        self._jobs = {}            # job_id -> pending payload
        self._in_flight = set()    # job_ids currently owned by a worker

        # ---- state guarded by _results_cond ----------------------------
        # A Condition (not a bare Lock) so consumers can block for results.
        self._results_cond = threading.Condition()
        self._results = {}         # job_id -> result
        self._errors = {}          # job_id -> exception raised by processor

    # ------------------------------------------------------------------ producer

    def add_job(self, job_id, data):
        """Register ``data`` under ``job_id``. Returns ``job_id``."""
        with self._jobs_lock:
            if job_id in self._in_flight:
                # Re-adding a claimed job would let it run twice.
                raise RuntimeError(
                    f"job {job_id!r} is currently being processed"
                )
            self._jobs[job_id] = data
        return job_id

    # -------------------------------------------------------------------- worker

    def process_job(self, job_id, processor):
        """Claim ``job_id`` and run ``processor`` on its payload.

        Returns ``True`` if *this* call performed the work, ``False`` if the
        job is unknown or was already claimed by another thread.
        """
        # ---- critical section: atomic claim -------------------------------
        # `pop` under the lock is a single atomic claim-and-read, which removes
        # both the check-then-act race and the read-then-delete race.
        with self._jobs_lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False          # unknown, or another thread won it
            self._in_flight.add(job_id)

        # ---- NO LOCK HERE: user code runs outside the critical section ----
        try:
            result = processor(data)
        except BaseException as exc:
            self._complete(job_id, error=exc)
            raise

        self._complete(job_id, result=result)
        return True

    def _complete(self, job_id, result=None, error=None):
        # Two locks taken one at a time — never nested, so no deadlock.
        with self._results_cond:
            if error is None:
                self._results[job_id] = result
            else:
                self._errors[job_id] = error
            self._results_cond.notify_all()

        with self._jobs_lock:
            self._in_flight.discard(job_id)

    # ---------------------------------------------------------------- consumer

    def get_result(self, job_id, default=None):
        """Return the result, or ``default`` if the job hasn't finished."""
        with self._results_cond:
            return self._results.get(job_id, default)

    def get_error(self, job_id, default=None):
        """Return the exception the processor raised, if any."""
        with self._results_cond:
            return self._errors.get(job_id, default)

    def is_done(self, job_id):
        """True once a result *or* an error is recorded for ``job_id``."""
        with self._results_cond:
            return job_id in self._results or job_id in self._errors

    def is_pending(self, job_id):
        """True while ``job_id`` is queued but not yet claimed."""
        with self._jobs_lock:
            return job_id in self._jobs

    def wait_for_result(self, job_id, timeout=None):
        """Block until the job completes or ``timeout`` elapses.

        Returns ``True`` if it completed, ``False`` on timeout. Use
        ``get_result`` / ``get_error`` to inspect the outcome.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._results_cond:
            while job_id not in self._results and job_id not in self._errors:
                if deadline is None:
                    self._results_cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._results_cond.wait(remaining)
            return True

    def __len__(self):
        with self._jobs_lock:
            return len(self._jobs)