from typing import Dict, Optional, List
import uuid

class JobQueue:
    def __init__(self):
        self._pending: List[Dict[str, object]] = []
        self._results: Dict[str, Optional[dict]] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        self._pending.append({
            "job_id": job_id,
            "data": data,
            "status": "pending"
        })
        return job_id

    def process(self) -> None:
        while self._pending:
            job = self._pending.pop(0)
            result = self._execute(job)
            self._results[job["job_id"]] = result

    def _execute(self, job: Dict[str, object]) -> dict:
        # Placeholder for job execution logic
        return {"job_id": job["job_id"], "status": "completed", "data": job["data"]}

    def get_result(self, job_id: str) -> Optional[dict]:
        return self._results.get(job_id)