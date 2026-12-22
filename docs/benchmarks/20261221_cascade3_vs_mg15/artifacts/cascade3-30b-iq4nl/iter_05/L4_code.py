import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Lock to ensure thread-safe access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Use the lock to ensure atomicity of the check-and-update process
        with self.lock:
            if job_id not in self.jobs:
                return False

            # 1. Capture the data and remove the job from the queue immediately.
            # This prevents other threads from attempting to process the same job_id.
            data = self.jobs.pop(job_id)

        # 2. Perform the heavy lifting (processing) outside the lock.
        # We don't want a slow processor to block other jobs from being added.
        try:
            result = processor(data)
        except Exception as e:
            # Store the error or handle it as appropriate for your use case
            result = f"Error: {str(e)}"

        # 3. Store the result and return it safely
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", "Sample Data")

    def my_processor(data):
        return f"Processed: {data}"

    queue.process_job("job1", my_processor)
    print(queue.get_result("job1")) # Output: Processed: Sample Data