import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results` dictionaries.
        # It makes check-and-remove, insertion, and result storage atomic.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the same lock acquisition. This prevents two threads
        # from both seeing the job and processing it twice, and
        # prevents a KeyError / race on `del self.jobs[job_id]`.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Do the (potentially slow) processing OUTSIDE the lock
        # so other threads can add/process/get jobs concurrently.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)