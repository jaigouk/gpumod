"""Thread-safe job queue."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Hashable, List

_MISSING = object()   # sentinel, distinguishable from a legitimate None payload


class JobQueue:
    """
    Concurrency contract:
      * `_jobs` / `_results` are touched only while holding `self._lock`.
      * `processor` is ALWAYS invoked with the lock released.
      * A job is claimed (removed from `_jobs`) inside one critical section,
        guaranteeing at-most-once processing.
    """

    def __init__(self) -> None:
        # Condition wrapping an RLock: works as a plain lock via
        # `with self._lock`, and doubles as a signal channel for wait_for_result.
        self._lock = threading.Condition(threading.RLock())
        self._jobs: Dict[Hashable, Any] = {}
        self._results: Dict[Hashable, Any] = {}

    # ---------- internal ----------

    def _claim(self, job_id) -> Any:
        """Atomically take ownership of a job.

        pop(key, default) performs the existence check AND the removal in a
        single critical section: of two racing threads exactly one gets the
        value, the other gets _MISSING.
        """
        with self._lock:
            return self._jobs.pop(job_id, _MISSING)

    # ---------- public API ----------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor: Callable[[Any], Any],
                    requeue_on_error: bool = True):
        data = self._claim(job_id)
        if data is _MISSING:
            return False                     # absent, or already claimed

        try:
            result = processor(data)         # <-- NO LOCK HELD
        except BaseException:
            # Preserves the original behaviour: a crashed processor leaves the
            # job queued so it can be retried. setdefault won't clobber a job
            # that another thread re-added under the same id.
            if requeue_on_error:
                with self._lock:
                    self._jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self._results[job_id] = result
            self._lock.notify_all()          # wake anyone waiting on a result
        return True

    def get_result(self, job_id, default=None):
        with self._lock:
            return self._results.get(job_id, default)

    def has_result(self, job_id) -> bool:
        with self._lock:
            return job_id in self._results

    def wait_for_result(self, job_id, timeout=None, default=None):
        """Block until the result lands. Returns `default` on timeout."""
        with self._lock:
            if not self._lock.wait_for(lambda: job_id in self._results, timeout):
                return default
            return self._results.get(job_id, default)

    def pending_jobs(self) -> List[Hashable]:
        with self._lock:
            return list(self._jobs)          # snapshot, never the live dict

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)