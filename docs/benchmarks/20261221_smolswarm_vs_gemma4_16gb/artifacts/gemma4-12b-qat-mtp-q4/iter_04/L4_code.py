import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Step 1: Atomically check for and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the job from the dictionary immediately.
            # This ensures no other thread can pick up this specific job_id.
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside of the lock.
        # This allows multiple threads to run 'processor' in parallel.
        result = processor(data)

        # Step 3: Atomically store the result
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

    def sample_processor(data):
        # Simulate work
        time.sleep(random.uniform(0.1, 0.5))
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("task_1", "Data A")
    queue.add_job("task_2", "Data B")

    # Simulate two threads trying to process the same job
    # (One will succeed, the other will return False)
    t1 = threading.Thread(target=queue.process_job, args=("task_1", sample_processor))
    t2 = threading.Thread(target=queue.process_job, args=("task_1", sample_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result 1: {queue.get_result('task_1')}")