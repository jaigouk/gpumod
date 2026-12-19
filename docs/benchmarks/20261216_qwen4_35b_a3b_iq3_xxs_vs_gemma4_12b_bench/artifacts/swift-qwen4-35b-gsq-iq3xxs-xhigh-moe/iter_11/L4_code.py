import threading


class JobQueue:
    """Thread-safe job queue.

    A single re-entrant lock guards the shared dicts. Jobs are 'claimed'
    (removed from `jobs`) atomically, so exactly one thread ever processes a
    given job_id, while `processor` itself runs without holding the lock.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Critical section #1: atomic claim. Only the thread that pops the
        # job can process it -> no duplicate work, no KeyError on removal.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Lock released: processor may run concurrently with other jobs.
        try:
            result = processor(data)
        except Exception:
            # Don't silently lose the job on failure; put it back so a
            # retry can pick it up. (Swap for dead-letter/None if preferred.)
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Critical section #2: publish the result.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def pending(self):
        with self._lock:
            return len(self.jobs)