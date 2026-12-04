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
        # Atomically claim the job before doing any work.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor outside the lock so jobs can process in parallel
        # and processors don't deadlock on the queue lock.
        try:
            result = processor(data)
        except Exception:
            # Put the job back so it can be retried.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Atomically publish the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)