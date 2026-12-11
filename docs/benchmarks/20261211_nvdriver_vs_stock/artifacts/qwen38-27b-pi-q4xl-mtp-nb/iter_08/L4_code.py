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

            # Remove the job from the queue before processing to prevent 
            # duplicate processing by other threads.
            # Note: If the processor raises an exception, we might want 
            # to handle that differently (e.g., re-add or mark as failed).
            # For simplicity and atomicity of state transition, we remove it here.
            del self.jobs[job_id]

        # Process the job outside the lock to avoid blocking other threads 
        # during potentially long-running computation.
        # However, we must ensure that if processing fails, we don't lose track 
        # of the result or leave inconsistent state. 
        # In this simple fix, we assume processor does not raise exceptions 
        # or handle them internally. If it can raise, consider adding try/except 
        # and re-acquiring the lock to store error results.

        try:
            result = processor(data)
        except Exception as e:
            # Store the exception as the result or handle appropriately
            result = e

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)