from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_next_job(self) -> str | None:
        """Processes the next job in the FIFO queue."""
        if not self._queue:
            return None

        job_id, data = self._queue.popleft()
        # Simulate job processing by creating a result dictionary
        self._results[job_id] = {"status": "completed", "processed_data": data}
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

# Example usage matching the prompt:
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})

    # Simulating the processing step
    queue.process_next_job()

    # Retrieve result
    result = queue.get_result("job1")
    print(result)