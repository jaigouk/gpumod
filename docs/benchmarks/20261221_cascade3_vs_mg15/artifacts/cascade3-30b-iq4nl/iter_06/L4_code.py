import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Lock to synchronize access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock to ensure adding a job doesn't race with processing or deletion
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # First, we atomically "claim" the job by removing it from the queue.
        # By removing it from self.jobs inside the lock, we guarantee that 
        # no other thread can start processing this specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # The actual processing happens outside the lock to allow other 
        # unrelated jobs to be added or other pending jobs to be processed
        # without waiting for this specific CPU-bound task to finish.
        try:
            result = processor(data)
        except Exception as e:
            # In a production environment, you might want to store the error
            # in self.results[job_id] = e
            raise e

        # Lock to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Reading from a dictionary in Python is thread-safe, 
        # but we use the lock for consistency with the write operations.
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"value": 10})
    queue.add_job("job2", {"value": 20})

    def processor(data):
        return data["value"] * 2

    queue.process_job("job1", processor)
    queue.process_job("job2", processor)

    print(f"Result 1: {queue.get_result('job1')}")
    print(f"Result 2: {queue.get_result('job2')}")