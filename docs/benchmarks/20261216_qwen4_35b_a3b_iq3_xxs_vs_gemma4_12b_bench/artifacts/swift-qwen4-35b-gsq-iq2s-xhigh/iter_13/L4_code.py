import threading


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: check + remove happen under one lock acquisition,
        # so exactly one thread can win this job.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Processor runs OUTSIDE the lock: jobs process concurrently, and a
        # processor that calls back into the queue can't deadlock.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)