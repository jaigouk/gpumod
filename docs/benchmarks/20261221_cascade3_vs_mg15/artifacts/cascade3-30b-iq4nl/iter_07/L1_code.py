from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append({"id": job_id, "data": data})
        return job_id

    def process_next(self):
        if not self._queue:
            return None

        job = self._queue.popleft()
        job_id = job["id"]
        data = job["data"]

        # Simulate job processing logic
        result = {
            "job_id": job_id,
            "data": data,
            "status": "completed",
            "timestamp": "now"
        }
        self._results[job_id] = result
        return result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "process_data2"})

    queue.process_next() # Process job1
    print(queue.get_result("job1"))