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

        # Critical Section: Check and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Using .pop() ensures that only ONE thread successfully 
            # retrieves the data and removes it from the queue.
            data = self.jobs.pop(job_id)

        # Processing happens OUTSIDE the lock. 
        # This allows multiple jobs to be processed in parallel by different threads.
        try:
            result = processor(data)
        except Exception as e:
            print(f"Error processing job {job_id}: {e}")
            return False

        # Critical Section: Store the result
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

    def slow_processor(data):
        time.sleep(random.random()) # Simulate work
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("job1", "Task A")
    queue.add_job("job2", "Task B")

    # Simulate two threads trying to process the same job simultaneously
    t1 = threading.Thread(target=queue.process_job, args=("job1", slow_processor))
    t2 = threading.Thread(target=queue.process_job, args=("job1", slow_processor))

    t1.start()
    t2.start()

    t1.join()
    t2.join()

    print(f"Job 1 Result: {queue.get_result('job1')}")