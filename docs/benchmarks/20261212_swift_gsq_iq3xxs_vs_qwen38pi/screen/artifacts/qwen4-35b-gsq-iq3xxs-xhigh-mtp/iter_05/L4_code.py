import threading


class JobQueue:
    """Thread-safe job queue.

    A single lock guards every access to ``self._jobs`` and ``self._results``.
    One lock (rather than two) avoids any lock-ordering/deadlock concerns.
    The lock is never held while a user-supplied processor runs.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Critical section 1: atomically *claim* the job.
        # pop() combines the membership check and the removal, so no other
        # thread can claim this job_id -- whoever gets it, gets it once.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Outside the lock: the processor may take arbitrarily long, and may
        # call back into the queue without deadlocking.
        try:
            result = processor(data)
        except BaseException:
            # Don't lose the job on failure; make it retryable.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # Critical section 2: publish the result.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # Convenience accessors, also protected.
    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_jobs(self):
        with self._lock:
            return list(self._jobs)  # snapshot copy, never the live dict