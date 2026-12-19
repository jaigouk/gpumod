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
        # Atomically check for existence and claim the job
        # by removing it from the queue under lock.
        # This prevents multiple threads from processing
        # the same job_id concurrently.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to avoid blocking other threads
        # while doing potentially long work.
        try:
            result = processor(data)
        except Exception:
            # On failure, optionally put the job back or handle error.
            # Here we re-queue it atomically.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Atomically store the result under lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)