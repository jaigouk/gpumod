import threading


class JobQueue:
    """Thread-safe job queue.

    Invariant: every read/write of `jobs` or `results` happens under `_lock`.
    `processor` callbacks are always invoked with the lock released.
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
        with self._lock:
            if job_id not in self._jobs:
                return False
            # Atomic claim: pop under the lock so exactly one thread owns this job.
            data = self._jobs.pop(job_id)

        # Processed outside the lock -> parallelism, no deadlock on re-entry.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it isn't lost if the processor fails,
            # matching the original behaviour (del was never reached).
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # Optional helpers, same locking discipline:
    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def job_ids(self):
        with self._lock:
            return list(self._jobs)