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
        # 1. Claim the job atomically. Exactly one thread gets it,
        #    so the processor runs at most once and no KeyError is possible.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Do the expensive work WITHOUT holding the lock.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job if processing blew up.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # Small helpers that were previously racy if written by the caller.
    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def snapshot(self):
        with self._lock:
            return dict(self.jobs), dict(self.results)