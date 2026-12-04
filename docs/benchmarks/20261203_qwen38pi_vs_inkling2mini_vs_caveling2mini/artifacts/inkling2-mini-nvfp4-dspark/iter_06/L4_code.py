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
        # Atomically check and remove the job. Exactly one thread
        # will win this pop; others return False.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor WITHOUT holding the lock. This keeps the
        # critical section tiny, allows jobs to run concurrently, and
        # avoids deadlock if the processor calls back into the queue.
        try:
            result = processor(data)
        except Exception:
            # Re-queue so the job can be retried instead of being lost.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)