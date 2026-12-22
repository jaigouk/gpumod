import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both dicts. Use RLock if methods
        # need to call each other while holding the lock.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the lock. This ensures only one thread processes
        # a given job_id, preventing duplicate processing.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads are not blocked
        # while this job runs. The job is already claimed, so no
        # other thread can process it concurrently.
        result = processor(data)

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)