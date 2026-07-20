import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the shared dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically check and remove the job from the queue.
        # This prevents multiple threads from processing the same job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Execute the processor OUTSIDE the lock.
        # This allows other threads to add jobs or process other jobs 
        # while this thread is performing heavy computation/IO.
        result = processor(data)

        # 3. Atomically store the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(1)  # Simulate a long-running task
        return data * 2

    queue = JobQueue()
    queue.add_job(1, 10)
    queue.add_job(2, 20)

    # Demonstrate that multiple threads can work on different jobs simultaneously
    t1 = threading.Thread(target=queue.process_job, args=(1, slow_processor))
    t2 = threading.Thread(target=queue.process_job, args=(2, slow_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result 1: {queue.get_result(1)}")
    print(f"Result 2: {queue.get_result(2)}")