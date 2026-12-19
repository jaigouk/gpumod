import threading

_MISSING = object()  # sentinel, so None can be a legitimate payload


class JobQueue:
    """Thread-safe FIFO-agnostic job queue."""

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: exactly one thread gets the job; all others get _MISSING.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False

        # Run user code outside the lock so other queue ops aren't blocked
        # and so processor() can safely call back into the queue.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)