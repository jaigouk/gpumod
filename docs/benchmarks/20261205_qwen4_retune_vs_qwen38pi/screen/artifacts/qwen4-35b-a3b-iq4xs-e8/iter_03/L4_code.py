import threading
from typing import Any, Callable, Dict, Hashable, Optional


class JobQueue:
    """Thread-safe job queue.

    All access to the shared ``jobs`` and ``results`` mappings is serialised
    by one re-entrant lock.  Job ownership is *claimed* atomically, so exactly
    one worker can process any given job.
    """

    def __init__(self) -> None:
        # RLock (not Lock) so a `processor` callback can safely call back into
        # the queue from the same thread without deadlocking.
        self._lock = threading.RLock()
        self.jobs: Dict[Hashable, Any] = {}
        self.results: Dict[Hashable, Any] = {}

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id: Hashable, processor: Callable[[Any], Any]) -> bool:
        # ---- Phase 1: atomically claim the job -------------------------
        with self._lock:
            if job_id not in self.jobs:
                return False
            # pop() = "check and take" in one atomic step. If two threads race
            # here, only one gets the job; the other sees it missing and bails out.
            data = self.jobs.pop(job_id)

        # ---- Phase 2: run user code OUTSIDE the lock -------------------
        try:
            result = processor(data)
        except BaseException:
            with self._lock:
                # Preserve the original behaviour: a failed job stays queued so
                # it can be retried. setdefault() avoids clobbering newer data
                # that a concurrent add_job() may have installed.
                self.jobs.setdefault(job_id, data)
            raise

        # ---- Phase 3: atomically publish the result --------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id: Hashable) -> Optional[Any]:
        with self._lock:
            return self.results.get(job_id)

    # --- small helpers, all lock-protected ------------------------------
    def has_job(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self.jobs

    def __len__(self) -> int:
        with self._lock:
            return len(self.jobs)