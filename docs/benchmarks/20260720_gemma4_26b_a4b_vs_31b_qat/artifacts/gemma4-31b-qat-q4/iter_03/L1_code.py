from collections import deque

class JobQueue:
    def __init__(self):
        self.queue = deque()
        self.results = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self.queue.append((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        return self.results.get(job_id)

    def process_next_job(self) -> str | None:
        if not self.queue:
            return None

        job_id, data = self.queue.popleft()
        # Simulate processing logic
        result = {"status": "success", "processed_data": data}
        self.results[job_id] = result
        return job_id