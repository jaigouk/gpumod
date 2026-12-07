import threading
from typing import Any, Callable, Dict, Hashable, Optional


class JobQueue:
    """Thread-safe job queue.

    All access to the internal state is guarded by a single reentrant lock,
    so job claiming, result publishing and lookups are mutually exclusive.
    """

    # Sentinel so we can distinguish "absent" from a stored value of None.
    _MISSING = object()

    def __init__(self) -> None:
        # RLock: reentrant, so internal helpers may call each other safely.
        self._lock = threading.RLock()
        self.jobs: Dict[Hashable, Any] = {}
        self.results: Dict[Hashable, Any] = {}

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id: Hashable, processor: Callable[[Any], Any]) -> bool:
        """Claim and run a job. Returns True if this thread consumed it.

        Returns False if the job is unknown or was already claimed by
        another thread -- exactly-once semantics per job_id.
        """
        # --- Atomic claim: check + remove in one critical section ---
        with self._lock:
            data = self.jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        # --- Run user code OUTSIDE the lock ---
        # Holding the lock during processor() would serialise all jobs and
        # risk deadlocks if the processor touches the queue.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job; put it back and let the error
            # propagate to the caller.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- Publish result under the lock ---
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id: Hashable) -> Optional[Any]:
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self.jobs

    def pending_job_ids(self) -> list:
        with self._lock:
            return list(self.jobs)  # copy, so the caller can't see live state