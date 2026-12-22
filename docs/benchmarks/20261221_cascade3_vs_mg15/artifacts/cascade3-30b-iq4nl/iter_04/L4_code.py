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
            # Remove the job from the queue immediately to prevent
            # other threads from picking it up while it's processing.
            del self.jobs[job_id]

        # Process outside the lock so a slow processor doesn't block
        # other threads from adding or checking jobs.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)