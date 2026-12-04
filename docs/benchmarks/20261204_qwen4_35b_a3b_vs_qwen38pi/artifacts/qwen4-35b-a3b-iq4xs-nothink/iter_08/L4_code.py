import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()  # Protects jobs dict
        self._results_lock = threading.Lock()  # Protects results dict

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to safely check and retrieve the job atomically
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            del self.jobs[job_id]

        # Process outside the lock so other operations aren't blocked
        result = processor(data)

        # Separate lock for results
        with self._results_lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._results_lock:
            return self.results.get(job_id)