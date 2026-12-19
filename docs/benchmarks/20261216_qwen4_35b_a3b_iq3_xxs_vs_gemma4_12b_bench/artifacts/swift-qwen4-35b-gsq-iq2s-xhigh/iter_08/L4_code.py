import threading


class JobQueue:
    """Thread-safe job queue. Each job is processed at most once."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Claim the job atomically: the existence check and the removal happen
        # in one critical section, so exactly one thread can win this job.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run the processor OUTSIDE the lock. It may be slow or blocking, and
        # no shared state is touched here, so this does not serialize work.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)