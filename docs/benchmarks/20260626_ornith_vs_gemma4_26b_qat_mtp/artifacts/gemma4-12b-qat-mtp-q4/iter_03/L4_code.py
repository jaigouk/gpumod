import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the jobs and results dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and remove the job from the queue
        # By using .pop(), we ensure only ONE thread can successfully 
        # retrieve the data for a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside of the lock.
        # This allows multiple threads to run the processor() 
        # function in parallel.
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

    def slow_processor(data):
        time.sleep(random.random())  # Simulate work
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("job1", "Some Data")

    # Simulate multiple threads trying to process the same job
    def worker():
        success = queue.process_job("job1", slow_processor)
        print(f"Thread {threading.current_thread().name} success: {success}")

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads: t.start()
    for t in threads: t.join()

    print(f"Final Result: {queue.get_result('job1')}")