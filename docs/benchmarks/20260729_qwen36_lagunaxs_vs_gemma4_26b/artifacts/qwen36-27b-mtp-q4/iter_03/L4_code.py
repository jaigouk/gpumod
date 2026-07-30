import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the write to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and retrieve the job.
        # We use pop() to atomically remove the job from the queue.
        # This prevents the race condition where multiple threads 
        # might check for the job's existence and try to process it.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process the job outside the lock.
        # Releasing the lock here allows other threads to add or process jobs
        # concurrently while this job is being worked on.
        result = processor(data)

        # Acquire lock again to safely store the result.
        with self.lock:
            self.results[job_id] = result
            # Note: The job was already removed from self.jobs via pop() above.
            # If strict adherence to deleting AFTER processing is required,
            # one would need to hold the lock during processing, which serializes the queue.
            # The pop() approach is the standard thread-safe pattern for job queues.

        return True

    def get_result(self, job_id):
        # Protect the read from self.results
        with self.lock:
            return self.results.get(job_id)