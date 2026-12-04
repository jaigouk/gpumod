import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}            # pending jobs
        self._results = {}         # completed results
        self._in_progress = set()  # jobs currently being processed

    def add_job(self, job_id, data):
        with self._lock:
            if job_id in self._jobs or job_id in self._in_progress:
                raise ValueError(f"Job {job_id!r} already exists")
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: only one thread can win this check-and-pop.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)
            self._in_progress.add(job_id)

        # Run the processor OUTSIDE the lock so other jobs aren't serialized.
        try:
            result = processor(data)
        except Exception:
            # Clean up the claim and restore the job so it can be retried.
            with self._lock:
                self._in_progress.discard(job_id)
                self._jobs[job_id] = data
            raise

        # Publish the result and release the claim atomically.
        with self._lock:
            self._results[job_id] = result
            self._in_progress.discard(job_id)
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)