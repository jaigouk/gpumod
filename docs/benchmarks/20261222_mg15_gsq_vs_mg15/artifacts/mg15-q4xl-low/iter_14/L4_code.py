import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both dicts. Only hold it for short
        # critical sections (dict access), never while running
        # user code (processor), to avoid blocking other threads
        # and deadlocks.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under one lock acquisition. This prevents two threads
        # from both seeing the job and processing it twice.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run processor outside the lock - it may be slow.
        # The job is already claimed, so no other thread can
        # process the same job_id concurrently.
        try:
            result = processor(data)
        except Exception:
            # Optional: restore the job on failure so it can be retried
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)