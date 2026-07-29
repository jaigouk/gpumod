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

            # Fixed: Race condition eliminated by holding lock during the entire operation
            # Check again to make sure no other thread processed it in between
            if job_id in self.jobs and self.jobs[job_id] == data:
                self.results[job_id] = result
                del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)