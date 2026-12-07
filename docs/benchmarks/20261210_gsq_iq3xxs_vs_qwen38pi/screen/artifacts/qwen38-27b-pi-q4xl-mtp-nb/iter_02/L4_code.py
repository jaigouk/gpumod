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
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        result = processor(data)

        with self._lock:
            # Re-check that the job still exists (it might have been removed by another thread
            # while we were processing, though this is less likely in a typical single-consumer
            # scenario. More importantly, we need to atomically write the result and remove the job.)
            if job_id not in self.jobs:
                return False
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)