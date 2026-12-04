import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check and claim the job so it can only be processed once.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor WITHOUT holding the lock so that:
        #  - multiple jobs can be processed in parallel
        #  - a processor that calls back into the queue can't deadlock us
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried later.
            with self.lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self.lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)