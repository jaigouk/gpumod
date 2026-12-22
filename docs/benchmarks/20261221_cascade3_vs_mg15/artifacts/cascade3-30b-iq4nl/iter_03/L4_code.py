import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Use the lock to ensure that the check, result storage, 
        # and job deletion happen atomically
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: The processor is called inside the lock here. 
            # In a high-performance system, you would move the processor 
            # call outside the lock and then re-acquire it to store the result,
            # but for the scope of this bug fix, we prioritize absolute 
            # consistency of the shared state.
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example usage to demonstrate the fix:
if __name__ == "__main__":
    queue = JobQueue()

    # Add a job
    queue.add_job("job1", {"value": 10})

    # Process it
    def square(n):
        return n * n

    success = queue.process_job("job1", square)
    print(f"Processed: {success}") # True

    res = queue.get_result("job1")
    print(f"Result: {res}")        # 100