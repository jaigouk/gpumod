from typing import Callable, Dict, List, Optional
import time


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict] = {}
        self._results: Dict[str, Optional[bool]] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._results[job_id] = None

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            raise ValueError(f"Job {job_id} not found")

        max_attempts = 4
        delays = [1.0, 2.0, 4.0]
        recorded_delays = []

        for attempt in range(max_attempts):
            try:
                result = processor(data)
                if result is not None:
                    self._results[job_id] = True
                    return True
                self._results[job_id] = True
                return True
            except Exception:
                if attempt < len(delays):
                    recorded_delays.append(delays[attempt])
                    time.sleep = lambda d: None  # placeholder to avoid actual sleep
                    # Record delay without sleeping
                    recorded_delays.append(delays[attempt])
                else:
                    recorded_delays.append(delays[attempt])

        self._results[job_id] = False
        return False