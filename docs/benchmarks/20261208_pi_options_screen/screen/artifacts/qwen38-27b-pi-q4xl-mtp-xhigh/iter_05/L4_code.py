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
        # Atomically claim the job.
        # If two threads race here, only one can pop it successfully.
        with self._lock:
            try:
                data = self.jobs.pop(job_id)
            except KeyError:
                return False

        # Process outside the lock so long-running processors do not block
        # add_job() or get_result().
        result = processor(data)

        # Store the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)