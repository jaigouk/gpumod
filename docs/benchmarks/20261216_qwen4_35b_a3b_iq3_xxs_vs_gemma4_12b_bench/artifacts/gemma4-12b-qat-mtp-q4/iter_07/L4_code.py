import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Retrieve the job and remove it from the queue atomically
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Using pop() ensures that once a thread takes a job, 
            # no other thread can access it.
            data = self.jobs.pop(job_id)

        # Phase 2: Execute the processor.
        # We do NOT hold the lock during processing to allow other 
        # threads to add or process other jobs concurrently.
        result = processor(data)

        # Phase 3: Store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)