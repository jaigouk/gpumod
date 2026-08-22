import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock for thread-safe dictionary operations
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Atomically claim the job
        with self._lock:
            if job_id not in self.jobs:
                return False

            # pop() removes and returns the value in one atomic step
            # within our lock, ensuring no other thread can pick it up.
            data = self.jobs.pop(job_id)

        # Phase 2: Process the data (Outside the lock)
        # We release the lock here so other threads can process 
        # other jobs concurrently.
        result = processor(data)

        # Phase 3: Atomically store the result
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)