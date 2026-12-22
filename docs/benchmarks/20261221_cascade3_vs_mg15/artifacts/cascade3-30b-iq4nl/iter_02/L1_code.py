from collections import deque

class JobQueue:
    def __init__(self):
        self._queue = deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_jobs(self) -> None:
        while self._queue:
            job_id, data = self._queue.popleft()
            # Simulate job processing by storing the data as the result
            self._results[job_id] = {
                "job_id": job_id,
                "data": data,
                "status": "completed"
            }

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "process_data_2"})

    queue.process_jobs()

    print(queue.get_result("job1")) # {'job_id': 'job1', 'data': {'task': 'process_data'}, 'status': 'completed'}
    print(queue.get_result("nonexistent")) # None