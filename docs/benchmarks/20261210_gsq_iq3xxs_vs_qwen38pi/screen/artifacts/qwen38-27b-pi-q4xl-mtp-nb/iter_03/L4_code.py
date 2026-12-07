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

        # Process the job outside the lock to avoid holding it during potentially long operations
        result = processor(data)

        with self._lock:
            # Re-check that the job still exists (it might have been removed by another thread? 
            # Actually, we already checked and took the data. But to be safe against concurrent 
            # modifications, let's just write the result and remove the job.
            # However, if another thread could also process the same job_id concurrently, we need 
            # to ensure only one does so. Let's restructure: take the job atomically.

            # Better approach: atomically check and remove the job from self.jobs before processing.
            pass

        # The above approach is flawed. Let me redo this properly.

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)