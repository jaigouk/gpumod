import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Lock to prevent concurrent access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Use lock to ensure thread-safe insertion into the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Use lock to safely check for existence and retrieve the data
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        # Perform the processing outside the lock to allow other 
        # threads to check/add jobs while a long-running processor is working.
        result = processor(data)

        # Use lock to safely update results and remove the processed job
        with self.lock:
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Use lock to safely read from the results dictionary
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("1", "Process me")

    def my_processor(data):
        # Simulate work
        return f"Result for {data}"

    queue.process_job("1", my_processor)
    print(queue.get_result("1")) # Output: Result for Process me