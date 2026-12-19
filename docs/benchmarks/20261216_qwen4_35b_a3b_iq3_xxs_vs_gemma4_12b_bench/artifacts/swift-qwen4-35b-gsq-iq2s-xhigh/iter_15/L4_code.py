import threading


class JobQueue:
    def __init__(self):
        # Protects both `jobs` and `results`. One lock, not two: the invariant
        # spans both dicts (a job exists in `jobs` OR its result is in `results`).
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}
        self.errors = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Critical section #1: check + claim must be atomic, so exactly one
        # thread ever gets a given job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # pop is the atomic claim; no later `del`

        # Processor runs OUTSIDE the lock (unbounded user code, may re-enter queue).
        try:
            result = processor(data)
        except Exception as exc:
            with self._lock:
                self.errors[job_id] = exc
            return False

        # Critical section #2: publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def get_error(self, job_id):
        with self._lock:
            return self.errors.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def __len__(self):
        with self._lock:
            return len(self.jobs)