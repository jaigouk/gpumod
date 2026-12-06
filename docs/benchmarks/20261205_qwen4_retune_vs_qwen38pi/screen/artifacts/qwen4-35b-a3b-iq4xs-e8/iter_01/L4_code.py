import threading
from typing import Any, Callable, Dict, Hashable, Optional


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * A job can be processed at most once, even if many threads call
        process_job() with the same job_id concurrently.
      * process_job() returns False (never raises KeyError) for jobs that
        were already claimed by another worker.
      * processor() callbacks are invoked WITHOUT the queue lock held, so slow
        jobs do not serialise the queue.
      * Internal dicts are only ever mutated while the lock is held, so a
        reader never observes a half-updated queue.
    """

    def __init__(self) -> None:
        self._jobs: Dict[Hashable, Any] = {}
        self._results: Dict[Hashable, Any] = {}
        # RLock: re-entrant so subclasses / callbacks that re-enter the queue
        # from a thread already holding the lock can't deadlock themselves.
        self._lock = threading.RLock()

    # ---------------- producer side ----------------

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---------------- worker side ----------------

    def process_job(self, job_id: Hashable, processor: Callable[[Any], Any]) -> bool:
        # --- CRITICAL SECTION 1: claim the job -------------------------
        # `pop` under the lock makes check + remove a single atomic step, so
        # exactly one caller can win the job. This is what kills the
        # duplicate-processing race and the KeyError on delete.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # --- Outside the lock: run untrusted / slow user code ----------
        # Holding the lock here would serialise all processing.
        try:
            result = processor(data)
        except BaseException:
            # Preserve the original semantics: a failed job stays pending so it
            # can be retried, rather than silently vanishing.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # --- CRITICAL SECTION 2: publish the result --------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ---------------- consumer side ----------------

    def get_result(self, job_id: Hashable, default: Any = None) -> Any:
        with self._lock:
            return self._results.get(job_id, default)

    def has_result(self, job_id: Hashable) -> bool:
        """Distinguishes 'result is None' from 'no result yet'."""
        with self._lock:
            return job_id in self._results

    def has_job(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self._jobs

    def pending_jobs(self) -> list:
        with self._lock:
            return list(self._jobs)

    # Backwards-compatible read-only views of the old public attributes.
    # Callers that used to mutate .jobs / .results directly must use the
    # methods above instead.
    @property
    def jobs(self) -> Dict[Hashable, Any]:
        with self._lock:
            return dict(self._jobs)

    @property
    def results(self) -> Dict[Hashable, Any]:
        with self._lock:
            return dict(self._results)