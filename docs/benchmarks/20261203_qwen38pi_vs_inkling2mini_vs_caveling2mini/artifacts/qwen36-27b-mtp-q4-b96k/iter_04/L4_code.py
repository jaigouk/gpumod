import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared resources
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock to safely modify the shared jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to ensure atomicity of the check-process-update sequence.
        # Note: We hold the lock during processor(data) to prevent other threads 
        # from accessing or modifying the job state (like deleting it) while it is being processed.
        # This preserves the original logic where the job remains in the queue until processing is complete.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Process the job
            result = processor(data)

            # Update results and remove job from queue
            self.results[job_id] = result
            del self.jobs[job_id]

            return True

    def get_result(self, job_id):
        # Acquire lock to safely read from the shared results dictionary
        with self.lock:
            return self.results.get(job_id)