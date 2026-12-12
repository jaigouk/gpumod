import threading


class JobQueue:
    """Thread-safe job queue.

    All access to the internal state is guarded by a single lock. One lock
    (rather than one per dict) avoids lock-ordering issues and keeps the
    "check-and-claim" step atomic.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically *claim* the job. pop() under the lock means only one
        # caller can ever obtain `data` for a given job_id, so duplicate
        # processing is impossible and no KeyError can occur.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # The processor runs OUTSIDE the lock, so jobs still process
        # concurrently instead of being serialized by the queue's lock.
        try:
            result = processor(data)
        except BaseException:
            # Re-queue: a failing processor must not silently lose the job.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def pending_jobs(self):
        with self._lock:
            return list(self._jobs)