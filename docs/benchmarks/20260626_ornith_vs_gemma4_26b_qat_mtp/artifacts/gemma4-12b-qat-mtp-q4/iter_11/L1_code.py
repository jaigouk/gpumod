from collections import deque
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        # Internal queue to maintain FIFO order
        self.queue = deque()
        # Dictionary to store results of completed jobs
        self.results: Dict[str, dict] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        """
        Add a job to the queue.
        :param job_id: A unique identifier for the job.
        :param data: The data associated with the job.
        :return: The job_id.
        """
        self.queue.append({"id": job_id, "data": data})
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """
        Get the result of a completed job.
        :param job_id: The unique identifier of the job.
        :return: The result dictionary if finished, otherwise None.
        """
        return self.results.get(job_id)

    def _complete_job(self, job_id: str, result: dict):
        """
        Internal helper to update the results dictionary.
        (Used to satisfy the 'processed' state requirement).
        """
        self.results[job_id] = result