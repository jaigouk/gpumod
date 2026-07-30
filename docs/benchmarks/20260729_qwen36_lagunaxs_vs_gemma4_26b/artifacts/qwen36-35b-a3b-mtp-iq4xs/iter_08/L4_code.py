import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize the lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Protect the addition of jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Acquire lock to safely check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # 4. Use pop to atomically retrieve and remove the job.
            # This ensures that only one thread can process this specific job_id.
            # It also removes the job from the queue immediately, 
            # preventing it from being processed again if the processor fails.
            data = self.jobs.pop(job_id)

        # 5. Process the job outside the lock to allow other threads to work concurrently.
        # (Assuming the processor is the time-consuming part).
        result = processor(data)

        # 6. Acquire lock to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 7. Protect reading of results
        with self.lock:
            return self.results.get(job_id)