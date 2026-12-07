import threading
from typing import Any, Callable, Hashable


class JobQueue:
    """Thread-safe job queue.

    Invariant (enforced under ``self._lock``): a job_id is either in ``_jobs``
    (pending) or in ``_results`` (done) -- never both, never none after success.
    Exactly one thread can claim a job, so its processor runs at most once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Condition sharing the same lock, so threads can wait for a result.
        self._done = threading.Condition(self._lock)
        self._jobs: dict[Hashable, Any] = {}
        self._results: dict[Hashable, Any] = {}

    # ------------------------------------------------------------------ producer

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            if job_id in self._jobs or job_id in self._results:
                # Overwriting an in-flight job would silently change what a
                # worker already claimed, so refuse instead.
                raise ValueError(f"job {job_id!r} already added")
            self._jobs[job_id] = data
            self._done.notify_all()
        return job_id

    # ------------------------------------------------------------------- worker

    def process_job(
        self,
        job_id: Hashable,
        processor: Callable[[Any], Any],
        *,
        requeue_on_error: bool = True,
    ) -> bool:
        """Run ``processor`` on ``job_id``. Returns True if this call won the job."""
        with self._lock:
            if job_id not in self._jobs:
                return False                      # missing, or already claimed
            data = self._jobs.pop(job_id)         # ATOMIC CLAIM -- single winner

        # Lock released before running user code:
        #   * other threads can add/read while this job runs
        #   * no deadlock if processor calls back into the queue
        #   * long work isn't serialized behind the lock
        try:
            result = processor(data)
        except Exception:
            with self._lock:
                if requeue_on_error and job_id not in self._results:
                    self._jobs.setdefault(job_id, data)
                self._done.notify_all()
            raise
        else:
            with self._lock:
                self._results[job_id] = result
                self._done.notify_all()
            return True

    def drain(self, processor: Callable[[Any], Any]) -> int:
        """Claim and process every pending job; returns the number processed."""
        with self._lock:
            claimed = [(jid, self._jobs.pop(jid)) for jid in list(self._jobs)]
        for job_id, data in claimed:
            try:
                result = processor(data)
            except Exception:
                with self._lock:
                    self._jobs.setdefault(job_id, data)
                    self._done.notify_all()
                continue
            with self._lock:
                self._results[job_id] = result
                self._done.notify_all()
        return len(claimed)

    # ------------------------------------------------------------------- reader

    def get_result(self, job_id: Hashable, timeout: float | None = None) -> Any:
        with self._lock:
            if job_id in self._results:
                return self._results[job_id]
            if timeout is None:
                return None
            if not self._done.wait_for(lambda: job_id in self._results, timeout):
                return None
            return self._results[job_id]

    def has_job(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self._jobs

    def pending_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def snapshot(self) -> tuple[dict, dict]:
        """Consistent view of both dicts (copies) under one lock acquisition."""
        with self._lock:
            return dict(self._jobs), dict(self._results)