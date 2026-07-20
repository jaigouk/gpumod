import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Extract data atomically. 
        # We "pop" the job immediately so other threads know it is being handled.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Process the job OUTSIDE the lock.
        # This is crucial: if the processor function is slow, we don't want to 
        # block other threads from adding jobs or retrieving results.
        result = processor(data)

        # 3. Store the result atomically.
        with self._lock:
            self.results[job_id] = result
            return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# Example Usage
if __name__ == "__main__":
    def dummy_processor(data):
        return data * 2

    queue = JobQueue()
    queue.add_job("task1", 10)

    # Simulate concurrent processing attempts
    def worker():
        success = queue.process_job("task1", dummy_processor)
        print(f"Thread {threading.current_thread().name} processed job: {success}")

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads: t.start()
    for t in threads: t.join()

    print(f"Result: {queue.get_result('task1')}")