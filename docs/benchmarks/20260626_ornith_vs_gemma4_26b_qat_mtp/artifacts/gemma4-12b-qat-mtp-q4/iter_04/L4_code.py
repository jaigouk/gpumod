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

        # Critical Section: Claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # .pop() is atomic and removes the item, 
            # ensuring no other thread can process this job_id.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock.
        # This allows other threads to process different jobs 
        # simultaneously while this one is working.
        result = processor(data)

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

    def slow_processor(data):
        time.sleep(1)  # Simulate a heavy task
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("job1", "Task A")
    queue.add_job("job2", "Task B")

    # Simulating two threads trying to grab the same job
    # One should succeed, the other should return False
    t1 = threading.Thread(target=queue.process_job, args=("job1", slow_processor))
    t2 = threading.Thread(target=queue.process_job, args=("job1", slow_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result of job1: {queue.get_result('job1')}")