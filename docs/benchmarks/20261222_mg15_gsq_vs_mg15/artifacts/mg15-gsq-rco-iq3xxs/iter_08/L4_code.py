import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results` to make
        # check-and-claim atomic and prevent duplicate processing.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the lock. Only one thread can claim a given job_id,
        # so duplicate concurrent processing is impossible.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Do NOT hold the lock while running user code. This allows
        # other jobs to be added/claimed concurrently and avoids
        # deadlock if the processor calls back into the queue.
        result = processor(data)

        # Atomically publish the result under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)