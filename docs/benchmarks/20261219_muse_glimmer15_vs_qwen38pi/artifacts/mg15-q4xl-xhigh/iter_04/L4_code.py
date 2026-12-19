import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock guards all access to self.jobs and self.results
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check for the job AND claim it.
        # Only one thread can win this race; others see the job
        # as already claimed and return False.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to allow parallel processing
        # of different jobs and to avoid deadlock if processor()
        # calls back into the queue.
        result = processor(data)

        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)