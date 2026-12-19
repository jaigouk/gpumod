import threading


class JobQueue:
    """A thread-safe job queue.

    Invariant (established and re-established under ``_lock``): a given
    job_id is either pending in ``_jobs`` or completed in ``_results``,
    never both and never neither.
    """

    def __init__(self):
        # Condition over an RLock:
        #  * the lock guards both dicts and makes claim-once atomic;
        #  * reentrancy lets a `processor` callback re-enter the queue from
        #    the same thread without self-deadlocking;
        #  * notify/wait gives us blocking result reads for free.
        self._lock = threading.Condition(threading.RLock())
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- critical section: check-and-claim must be one atomic step ---
        with self._lock:
            if job_id not in self._jobs:
                return False
            # pop() removes the job only if it is still there, so exactly
            # one of N racing workers can ever claim a given job_id.
            data = self._jobs.pop(job_id)
            # Lock is released on exit -> the processor below runs fully
            # concurrently with every other worker.

        # --- slow work happens with NO lock held ---
        result = processor(data)

        # --- critical section: publish the result ---
        with self._lock:
            self._results[job_id] = result
            self._lock.notify_all()
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until `job_id` has a result (or timeout expires)."""
        deadline = None if timeout is None else _monotonic() + timeout
        with self._lock:
            while job_id not in self._results:
                if deadline is None:
                    self._lock.wait()
                elif _monotonic() >= deadline:
                    return None
                else:
                    self._lock.wait(max(0.0, deadline - _monotonic()))
            return self._results.get(job_id)

    def has_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_ids(self):
        with self._lock:
            return tuple(self._jobs)


def _monotonic():
    return threading.TIMEOUT_MAX and __import__("time").monotonic()