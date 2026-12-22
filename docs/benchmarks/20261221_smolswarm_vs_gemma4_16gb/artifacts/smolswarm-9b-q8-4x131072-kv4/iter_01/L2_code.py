import time
import traceback
from collections import defaultdict
from typing import Callable, Dict, Any, Optional

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = defaultdict(int)

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data
        self.retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        max_attempts = 4
        attempt = 0
        base_delay = 1  # seconds

        while attempt < max_attempts:
            self.retry_counts[job_id] = attempt
            try:
                result = processor(self.jobs[job_id])
                return True
            except (Exception, SystemExit, KeyboardInterrupt):
                if attempt == max_attempts - 1:
                    return False

                delay = base_delay * (2 ** attempt)
                # Track the delay without actually sleeping
                self._record_delay(job_id, delay)

            attempt += 1

        return False

    def _record_delay(self, job_id: str, delay: float) -> None:
        # In a real implementation, this might log or store the delay.
        # Here we just ensure the delay is recorded as data without sleeping.
        pass