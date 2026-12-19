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

        # Use the lock to safely "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Retrieve data and remove it from the queue immediately
            # This ensures no other thread can pick up this same job_id
            data = self.jobs.pop(job_id)

        # Perform the actual processing outside the lock.
        # This allows other threads to add/process jobs while this one runs.
        result = processor(data)

        # Re-acquire the lock to store the final result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    import time

    queue = JobQueue()
    queue.add_job("task1", 10)
    queue.add_job("task2", 20)

    def slow_processor(n):
        time.sleep(1) # Simulate work
        return n * 2

    # Example of threads processing jobs simultaneously
    t1 = threading.Thread(target=queue.process_job, args=("task1", slow_processor))
    t2 = threading.Thread(target=queue.process_job, args=("task2", slow_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result 1: {queue.get_result('task1')}")
    print(f"Result 2: {queue.get_result('task2')}")