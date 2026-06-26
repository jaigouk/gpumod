import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A reentrant lock or a standard lock can be used. 
        # A standard Lock is sufficient here.
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and remove the job from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the item and returns it, 
            # ensuring only one thread can successfully "claim" the job.
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside of the lock.
        # This is crucial: if we held the lock here, only one job
        # could be processed at a time globally.
        result = processor(data)

        # Step 3: Atomically write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage ---
if __name__ == "__main__":
    import time
    import random

    def mock_processor(data):
        time.sleep(random.uniform(0.1, 0.5)) # Simulate work
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("job1", "Data A")
    queue.add_job("job2", "Data B")

    def worker(job_id):
        success = queue.process_job(job_id, mock_processor)
        print(f"Job {job_id} success: {success}")
        print(f"Result: {queue.get_result(job_id)}")

    # Create threads to process the same job simultaneously to test the fix
    t1 = threading.Thread(target=worker, args=("job1",))
    t2 = threading.Thread(target=worker, args=("job1",)) # Should only succeed once
    t3 = threading.Thread(target=worker, args=("job2",))

    t1.start()
    t2.start()
    t3.start()

    t1.join()
    t2.join()
    t3.join()