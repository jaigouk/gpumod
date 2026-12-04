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
        # Atomically claim the job — pops it and returns the data in one step.
        # This eliminates the check-then-act race and prevents double processing.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor OUTSIDE the lock so other threads aren't blocked
        # on potentially slow work, and so re-entrant calls to the queue
        # from within a processor can't deadlock.
        result = processor(data)

        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)