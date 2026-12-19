import threading


class JobQueue:
    def __init__(self):
        # RLock so a processor may safely call add_job/get_result
        # without self-deadlocking if the lock were ever held reentrantly.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically *claim* the job. Exactly one thread can pop it,
        # so duplicate processing is impossible and no KeyError can occur.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run user code WITHOUT holding the lock, so other threads
        # can add/fetch jobs while this processor is running.
        try:
            result = processor(data)
        except Exception:
            # Preserve original semantics: on failure the job stays queued
            # so it can be retried.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)