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
        # Atomically claim the job. Only one thread can pop it;
        # all others will see it as missing and return False.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            # Run user code outside the lock to allow parallelism
            # and prevent deadlock if processor re-enters the queue.
            result = processor(data)
        except Exception:
            # Preserve original behavior: job remains if processing fails.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)