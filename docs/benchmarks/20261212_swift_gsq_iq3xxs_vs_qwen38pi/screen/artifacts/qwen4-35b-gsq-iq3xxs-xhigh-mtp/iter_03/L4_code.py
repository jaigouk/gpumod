"""A thread-safe job queue."""

import threading
from typing import Any, Callable, Dict, Hashable, Set


class JobQueue:
    """Thread-safe job queue.

    Every public method may be called concurrently from any number of threads.

    Design rule: the lock is NEVER held while a caller-supplied processor runs.
    That keeps independent jobs running in parallel, and lets a processor call
    back into the queue (add_job / get_result) without deadlocking.
    """

    def __init__(self) -> None:
        self._jobs: Dict[Hashable, Any] = {}     # pending work
        self._in_flight: Set[Hashable] = set()   # claimed, currently processing
        self._results: Dict[Hashable, Any] = {}  # completed results
        self._lock = threading.RLock()           # one lock guards all three

    # ------------------------------------------------------------------ #
    # Producers
    # ------------------------------------------------------------------ #

    def add_job(self, job_id: Hashable, data: Any) -> Hashable:
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------ #
    # Consumers
    # ------------------------------------------------------------------ #

    def process_job(self, job_id: Hashable, processor: Callable[[Any], Any]) -> bool:
        """Run ``processor`` on the data for ``job_id``.

        Returns True  if THIS thread claimed and completed the job.
        Returns False if the job is unknown or was already claimed by
        another thread.
        """
        # ---- critical section: atomically CLAIM the job ----
        with self._lock:
            if job_id not in self._jobs:
                return False
            # pop() inside the lock makes "check" and "remove" one
            # indivisible step, so exactly one thread can ever win it.
            data = self._jobs.pop(job_id)
            self._in_flight.add(job_id)

        # ---- no lock held: safe to be slow, safe to re-enter ----
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the work; restore it so it can be retried.
            # setdefault() avoids clobbering a job re-added by another thread
            # while the processor was running.
            with self._lock:
                self._in_flight.discard(job_id)
                self._jobs.setdefault(job_id, data)
            raise

        # ---- critical section: publish the result ----
        with self._lock:
            self._in_flight.discard(job_id)
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ #
    # Readers
    # ------------------------------------------------------------------ #

    def get_result(self, job_id: Hashable) -> Any:
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self._results

    def is_pending(self, job_id: Hashable) -> bool:
        with self._lock:
            return job_id in self._jobs or job_id in self._in_flight

    def pending_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._in_flight)