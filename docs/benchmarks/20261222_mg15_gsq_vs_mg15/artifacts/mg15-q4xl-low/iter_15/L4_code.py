import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dicts. 
        # It is held only for short dict operations, NOT while
        # calling user-supplied processor(), to allow parallel processing
        # while still making check-and-remove atomic.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check existence and claim the job.
        # This prevents two threads from processing the same job_id:
        # the first thread pops it, the second sees it missing.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other jobs can be added,
        # claimed, and completed concurrently.
        try:
            result = processor(data)
        except Exception:
            # On failure, do not store a result. The job is already
            # claimed/removed, so it will not be retried by another
            # thread unless explicitly re-added.
            raise

        # Atomically store the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)