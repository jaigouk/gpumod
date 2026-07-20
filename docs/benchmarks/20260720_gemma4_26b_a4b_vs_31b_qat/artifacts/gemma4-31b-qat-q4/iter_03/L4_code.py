import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Synchronized Check-and-Extract
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Remove the job immediately so no other thread can process it
            data = self.jobs.pop(job_id)

        # 2. Processing (performed OUTSIDE the lock)
        # We release the lock during the actual processing to allow other 
        # threads to add or process different jobs in parallel.
        try:
            result = processor(data)
        except Exception as e:
            # Handle or log processing errors here if necessary
            raise e

        # 3. Synchronized Result Storage
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)