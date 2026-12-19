import threading

_MISSING = object()  # sentinel: distinguishes "no such job" from a None payload


class JobQueue:
    """Thread-safe job queue.

    All state is guarded by a single lock, and claiming a job is a single
    atomic operation, so each job is processed exactly once and no thread can
    observe a half-updated structure.
    """

    def __init__(self):
        self._jobs = {}      # job_id -> payload  (queued, not yet claimed)
        self._results = {}   # job_id -> result   (completed)
        # RLock (re-entrant) so that a processor calling back into the queue
        # can't deadlock if this code is ever restructured to hold the lock.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- CLAIM: one atomic pop.
        # Exactly one thread's pop returns the payload; everyone else gets
        # _MISSING and returns False. This closes the TOCTOU window that
        # caused duplicate processing and the KeyError on `del`.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # --- PROCESS: deliberately OUTSIDE the lock, so a slow processor
        # doesn't block add_job / get_result / other workers.
        try:
            result = processor(data)
        except BaseException:
            # The job was claimed but processing failed. Return it to the
            # queue instead of silently dropping it, then propagate.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- PUBLISH: atomic single write.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def snapshot(self):
        """A mutually consistent view of the whole queue (single lock hold)."""
        with self._lock:
            return dict(self._jobs), dict(self._results)