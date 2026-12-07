import threading


class JobQueue:
    """Thread-safe job queue.

    A single RLock guards every field. The critical insight is that the
    "does this job exist?" check and the "take this job" mutation must be
    one atomic step -- done here with ``dict.pop`` inside the lock, so the
    job is *claimed* by exactly one thread.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            # Atomic check-and-claim. Only one thread ever gets the job,
            # so a missing job can never raise KeyError here.
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False

        # NOTE: the lock is released before running user code. If we held it
        # here, every job would be serialized and a slow/blocked processor
        # would stall the entire queue (and could deadlock if the processor
        # calls back into the queue -- hence RLock is not enough; don't do it).
        try:
            result = processor(data)
        except Exception:
            # Job was claimed but failed; it is no longer pending.
            return False

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # Convenience helpers, also locked.
    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def get_all_results(self):
        with self._lock:
            return dict(self._results)   # copy, so caller can't mutate shared state