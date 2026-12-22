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
        # Atomically check and claim the job.
        # Popping it under the lock ensures only one thread can
        # process a given job_id, even if multiple threads call
        # process_job concurrently.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads are not blocked
        # while this (potentially slow) processor runs. The job is
        # already claimed, so no other thread can process it.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)