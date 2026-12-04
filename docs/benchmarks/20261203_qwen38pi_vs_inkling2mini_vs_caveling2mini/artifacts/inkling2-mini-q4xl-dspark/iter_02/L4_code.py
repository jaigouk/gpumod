import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Step 1: Atomically claim the job (check + remove in one locked block).
        # This guarantees only ONE thread can process a given job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Step 2: Process WITHOUT holding the lock.
        # Holding it here would serialize all jobs and risk deadlock
        # if the processor ever calls back into the queue.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried, then propagate the error.
            with self._lock:
                if job_id not in self.jobs:  # don't overwrite a re-added job
                    self.jobs[job_id] = data
            raise

        # Step 3: Atomically publish the result.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)