import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results`.
        # Use Lock (not RLock) since no method calls another locked method.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check-and-remove in one critical section.
        # Only one thread can win this pop; others see it missing and return False.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads aren't blocked
        # while processor() runs.
        try:
            result = processor(data)
        except Exception:
            # Optionally restore the job on failure, under the lock:
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Store result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)