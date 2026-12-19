import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * A job is claimed by exactly one thread (atomic pop under the lock).
      * `jobs` and `results` are only read/written while holding `self.lock`.
      * The user-supplied `processor` runs OUTSIDE the lock, so a slow job
        never blocks queue maintenance or other jobs.
    """

    def __init__(self):
        # One lock guards both dicts: every mutation site acquires it.
        # Lock (not RLock) because no method re-enters while holding it.
        self.lock = threading.Lock()
        self.jobs = {}      # must only be touched under self.lock
        self.results = {}   # must only be touched under self.lock

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # atomic claim: exactly one winner

        # Runs unlocked -> concurrent processing, no lock held during work.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job; restore it so it can be retried.
            with self.lock:
                self.jobs[job_id] = data
            raise

        with self.lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)