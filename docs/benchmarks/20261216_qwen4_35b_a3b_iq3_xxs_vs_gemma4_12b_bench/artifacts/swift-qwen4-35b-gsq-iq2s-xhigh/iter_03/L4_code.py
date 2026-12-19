import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: exactly one thread can pop it successfully.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Processor runs WITHOUT the lock so workers run concurrently and a
        # processor can safely call back into the queue.
        try:
            result = processor(data)
        except Exception:
            with self._lock:
                self.jobs[job_id] = data   # don't lose the job; allow retry
            return False

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)