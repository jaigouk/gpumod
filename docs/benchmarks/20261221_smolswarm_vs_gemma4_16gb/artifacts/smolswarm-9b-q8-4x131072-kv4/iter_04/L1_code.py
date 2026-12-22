import asyncio
from typing import Dict, Optional

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._job_ids: list[str] = []
        self._job_index: int = 0
        self._lock = asyncio.Lock()

    async def add_job(self, job_id: str, data: dict) -> str:
        async with self._lock:
            self._jobs[job_id] = {"status": "pending", "data": data}
            self._job_ids.append(job_id)
        return job_id

    async def process_job(self, job_id: str) -> Optional[dict]:
        async with self._lock:
            if job_id not in self._jobs:
                return None
            job = self._jobs[job_id]
            if job["status"] != "pending":
                return None
            job["status"] = "processing"

        # Simulate processing outside lock
        await asyncio.sleep(0.01)  # Simulate work
        result = {"processed": True, "data": self._jobs[job_id]["data"]}

        async with self._lock:
            self._jobs[job_id]["status"] = "completed"
            self._jobs[job_id]["result"] = result

        return result

    def get_result(self, job_id: str) -> Optional[dict]:
        if job_id not in self._jobs:
            return None
        return self._jobs[job_id].get("result")