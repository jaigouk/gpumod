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
        data = None

        # Use the lock to safely "pop" the job. 
        # pop() is atomic; it retrieves the data and removes the key 
        # in one step, ensuring no other thread can process the same job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Perform the actual processing OUTSIDE the lock.
        # This allows other threads to continue adding or 
        # processing other jobs while this one is running.
        result = processor(data)

        # Re-acquire the lock to safely store the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    import time

    def sample_processor(data):
        time.sleep(0.1)  # Simulate work
        return f"Processed: {data}"

    jq = JobQueue()
    jq.add_job("1", "Task A")
    jq.add_job("2", "Task B")

    # Simulate concurrent processing
    t1 = threading.Thread(target=jq.process_job, args=("1", sample_processor))
    t2 = threading.Thread(target=jq.process_job, args=("2", sample_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(jq.get_result("1"))
    print(jq.get_result("2"))