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
        # Atomically claim the job: check-and-remove under a single lock hold.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)  # only one thread can claim it

        # Run the processor OUTSIDE the lock so jobs don't block each other.
        try:
            result = processor(data)
        except Exception:
            # Return the job to the queue (retry) instead of losing it.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Publish the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)