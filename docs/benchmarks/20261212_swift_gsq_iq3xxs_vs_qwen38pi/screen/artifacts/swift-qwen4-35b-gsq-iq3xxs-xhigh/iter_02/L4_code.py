import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * `jobs` and `results` are only mutated while holding `_lock`.
      * A job is claimed with an atomic `pop`, so exactly one thread wins it.
      * `_lock` is never held while running caller-supplied code, so
        `processor` may safely call back into the queue and jobs process in
        parallel.
    """

    def __init__(self):
        self._lock = threading.Lock()   # guards jobs and results together
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim. The thread that gets the data is the only one that
        # may process this job; losers see the key already gone.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Runs outside the lock: enables concurrency and prevents deadlock
        # if `processor` re-enters add_job/process_job/get_result.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        with self._lock:
            return len(self.jobs)