import threading
from typing import Any, Callable, Optional

_MISSING = object()  # sentinel: distinguishes "no job" from a legitimately None value


class JobQueue:
    """Thread-safe single-pass job queue.

    `self._lock` guards `self._jobs` and `self._results`. The lock is held
    only for dictionary operations, never while calling a user-supplied
    processor.
    """

    def __init__(self):
        self._jobs: dict[Any, Any] = {}
        self._results: dict[Any, Any] = {}
        self._lock = threading.Lock()

    def add_job(self, job_id: Any, data: Any) -> Any:
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id: Any, processor: Callable[[Any], Any]) -> bool:
        # 1. Atomically claim the job. pop() returns _MISSING if another
        #    thread already claimed it, so each job is processed exactly once.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # 2. Run user code WITHOUT the lock (slow, may be reentrant).
        try:
            result = processor(data)
        except Exception:
            # Don't silently drop the job on failure; hand it back so it
            # can be retried, then propagate the error to the caller.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id: Any) -> Optional[Any]:
        with self._lock:
            return self._results.get(job_id)