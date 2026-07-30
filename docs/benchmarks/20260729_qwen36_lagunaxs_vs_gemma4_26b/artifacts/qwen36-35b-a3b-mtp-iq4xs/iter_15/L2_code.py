from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        backoff_delays = [1, 2, 4]
        retry_count = data.get("retry_count", 0)

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < len(backoff_delays):
                    data.setdefault("delays", []).append(backoff_delays[attempt])
                retry_count += 1
                data["retry_count"] = retry_count

        return False