import threading

# Sentinel: distinguishes "no such job" from a job whose data legitimately is None.
_MISSING = object()


class JobQueue:
    """Thread-safe job queue.

    All state transitions are guarded by a single mutex. The processor is invoked
    outside the lock so independent jobs can be processed concurrently, and so a
    processor that calls add_job()/get_result() cannot deadlock against itself.
    """

    def __init__(self):
        self.jobs = {}       # job_id -> pending data
        self.results = {}    # job_id -> result
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: only one thread can ever win a given job_id.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False  # never added, or already claimed by another thread

        try:
            result = processor(data)
        except Exception:
            with self._lock:
                self.jobs[job_id] = data  # preserve original semantics: job stays retryable
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)