import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the jobs and results dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Atomic "Claim"
        # We use the lock to check existence and remove the job in one step.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the item and returns it, ensuring 
            # only one thread can "own" this job data.
            data = self.jobs.pop(job_id)

        # Phase 2: Processing
        # We do NOT hold the lock here. This allows other threads 
        # to add/process other jobs concurrently.
        result = processor(data)

        # Phase 3: Atomic "Write"
        # Re-acquire the lock to save the result.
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
        time.sleep(0.1) # Simulate heavy work
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("task1", "Data A")
    queue.add_job("task2", "Data B")

    # Simulate concurrent processing
    t1 = threading.Thread(target=queue.process_job, args=("task1", sample_processor))
    t2 = threading.Thread(target=queue.process_job, args=("task2", sample_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(queue.get_result("task1"))
    print(queue.get_result("task2"))