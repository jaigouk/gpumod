import collections

class JobQueue:
    def __init__(self):
        self._queue = collections.deque()
        self._results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._queue.append((job_id, data))
        return job_id

    def process_jobs(self):
        while self._queue:
            job_id, data = self._queue.popleft()
            result = {"status": "success", "processed_data": data}
            self._results[job_id] = result

    def get_result(self, job_id: str) -> dict | None:
        return self._results.get(job_id)

# Example usage:
if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.process_jobs()
    result = queue.get_result(job_id)
    print(result)