import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both dictionaries.
        # Use RLock if processor() might call back into JobQueue methods.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job under the lock.
        # Popping it prevents other threads from processing the same
        # job_id concurrently, and prevents a duplicate delete.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process OUTSIDE the lock:
        # - Avoids holding the lock during slow / blocking work
        # - Prevents deadlock if processor() calls back into the queue
        try:
            result = processor(data)
        except Exception:
            # Optional: put the job back so it can be retried
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)