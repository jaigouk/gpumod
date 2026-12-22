import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results` dicts.
        # Dict operations are atomic in CPython, but check-then-act
        # sequences (check existence -> read -> delete, write result)
        # are not. The lock makes them atomic.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the lock. Only one thread can win this claim, so
        # the same job is never processed twice concurrently.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Do the (potentially slow) work OUTSIDE the lock so other
        # threads aren't blocked waiting for it.
        result = processor(data)

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)