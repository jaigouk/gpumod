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

            # Note: Holding the lock during processor(data) serializes processing.
            # If processors are slow, consider a more advanced design (e.g., 
            # remove job from queue under lock, then process outside lock, 
            # but this requires handling failure cases and double-processing prevention).
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)