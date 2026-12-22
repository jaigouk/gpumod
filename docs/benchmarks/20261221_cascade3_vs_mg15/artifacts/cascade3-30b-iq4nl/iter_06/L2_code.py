from typing import Any, Callable, Dict, List, Optional

class JobQueue:
    def __init__(self) -> None:
        self.jobs: Dict[str, Any] = {}
        self.retry_counts: Dict[str, int] = {}
        self.delay_history: Dict[str, List[int]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable[[Any], None]) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4
        delays = [1, 2, 4]
        retry_count = 0

        # Reset per-job tracking
        self.retry_counts[job_id] = 0
        self.delay_history[job_id] = []

        for attempt in range(max_attempts):
            try:
                processor(data)
                self.retry_counts[job_id] = retry_count
                return True
            except Exception:
                retry_count += 1
                if attempt == max_attempts - 1:
                    # Final attempt failed
                    self.retry_counts[job_id] = retry_count
                    return False

                # Record retry count and the delay that would have been used
                self.retry_counts[job_id] = retry_count
                if retry_count <= len(delays):
                    self.delay_history[job_id].append(delays[retry_count - 1])
                else:
                    self.delay_history[job_id].append(0)

        return False