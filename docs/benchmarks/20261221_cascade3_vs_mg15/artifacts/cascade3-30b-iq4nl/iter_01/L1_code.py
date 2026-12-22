import threading
from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._running = True

        # Start a background worker thread to process jobs in FIFO order
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def add_job(self, job_id: str, data: dict) -> str:
        with self._condition:
            self._queue.append((job_id, data))
            self._condition.notify()
        return job_id

    def _worker(self):
        while self._running or self._queue:
            with self._condition:
                # Wait until there is a job to process or the queue is stopped
                while not self._queue and self._running:
                    self._condition.wait()

                if not self._queue:
                    break

                job_id, data = self._queue.popleft()

            # Process the job (simulating work)
            result = {"status": "completed", "data": data}

            with self._condition:
                self._results[job_id] = result
                self._condition.notify_all()

    def get_result(self, job_id: str) -> dict | None:
        with self._condition:
            return self._results.get(job_id)

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "process_data_2"})

    # Simulate waiting for processing to complete
    import time
    time.sleep(0.1) 

    print(queue.get_result("job1"))