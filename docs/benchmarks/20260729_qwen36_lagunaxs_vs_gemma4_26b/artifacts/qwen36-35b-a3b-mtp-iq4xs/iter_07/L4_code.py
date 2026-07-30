import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to manage concurrent access
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock to safely write to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Lock to atomically check for the job and remove it.
        # This prevents multiple threads from processing the same job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Retrieve data and immediately remove the job from the queue
            data = self.jobs[job_id]
            del self.jobs[job_id]

        # Process the job outside the lock.
        # This is important for performance: if the processor takes time,
        # holding the lock would block other threads from adding jobs or checking results.
        result = processor(data)

        # Lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock to safely read from the results dictionary
        with self.lock:
            return self.results.get(job_id)