import threading
from typing import Any, Callable, Dict, Hashable


class JobQueue:
    """Thread-safe job queue.

    Every access to shared state is guarded by a single lock. `process_job`
    claims a job atomically (pop under the lock) so concurrent callers for the
    same job_id can never process it twice, and the user-supplied processor is
    executed *outside* the lock so slow jobs don't block the rest of the queue
    (and can't deadlock by calling back into the queue).

    An RLock is used rather than a Lock so that re-entrant calls (e.g. a
    processor invoking get_result) are safe.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[Hashable, Any] = {}
        self._results: Dict[Hashable, Any] = {}

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id: Hashable, processor: Callable[[Any], Any]) -> bool:
        """Run `processor` on the job's data.

        Returns True if this call claimed and processed the job, False if the
        job was absent or already claimed by another thread.
        """
        # 1. Claim the job atomically: exactly one thread ever sees it.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2. Run user code without the lock (no blocking, no deadlock).
        #    If it raises, put the job back so it can be retried.
        try:
            result = processor(data)
        except BaseException:
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id: Hashable) -> Any:
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id: Hashable) -> bool:
        """Distinguish 'no result yet' from 'result is None'."""
        with self._lock:
            return job_id in self._results

    def pending_count(self) -> int:
        with self._lock:
            return len(self._jobs)