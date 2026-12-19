import threading


class JobQueue:
    """Thread-safe job queue.

    Invariant: every `job_id` in `jobs` is owned by at most one thread at a time,
    and `jobs` / `results` are only touched while holding `self._lock`.
    """

    def __init__(self):
        self._lock = threading.Lock()  # guards self.jobs and self.results
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            if job_id in self.jobs:
                raise ValueError(f"job {job_id!r} is already queued")
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Claim the job atomically: check + remove in one critical section.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)  # pop = atomic "test and take"

        # 2. Run caller-supplied code OUTSIDE the lock so jobs process
        #    concurrently and a slow processor can't block the queue.
        result = processor(data)

        # 3. Publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)