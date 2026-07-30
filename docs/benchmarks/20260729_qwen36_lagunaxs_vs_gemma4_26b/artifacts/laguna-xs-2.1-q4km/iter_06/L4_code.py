import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock for thread-safe access to shared data

    def add_job(self, job_id, data):
        with self.lock:  # Acquire the lock before modifying `jobs`
            self.jobs[job_id] = data
        return job_id  # Job ID is returned after safely adding the job

    def process_job(self, job_id, processor):
        with self.lock:  # Lock critical section to ensure atomicity of checks and updates
            if job_id not in self.jobs:
                return False  # Early return if the job isn't present in the queue

            data = self.jobs[job_id]  # Safe access under lock

            # Perform the processing (could be slow operation)
            result = processor(data)

            self.results[job_id] = result  # Store result safely under lock
            del self.jobs[job_id]            # Remove job from queue atomically with storing result

        return True  # Return after releasing the lock

    def get_result(self, job_id):
        with self.lock:  # Protect access to `results` to prevent race conditions during reads/writes
            return self.results.get(job_id)