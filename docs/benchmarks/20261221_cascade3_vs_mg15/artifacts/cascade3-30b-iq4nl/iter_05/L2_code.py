from typing import Callable, Any

class JobQueue:
    def __init__(self) -> None:
        self.queue: dict[str, Any] = {}
        self.retry_counts: dict[str, int] = {}
        self.delays: dict[str, list[int]] = {}

    def add_job(self, job_id: str, data: Any) -> None:
        self.queue[job_id] = data

    def retry(self, job_id: str, processor: Callable[[Any], None]) -> bool:
        if job_id not in self.queue:
            return False

        data = self.queue[job_id]
        max_attempts = 4
        retries_done = self.retry_counts.get(job_id, 0)

        for attempt in range(max_attempts):
            try:
                processor(data)
                # Reset retry state on success
                self.retry_counts[job_id] = 0
                self.delays[job_id] = []
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    # No more retries left
                    return False

                # Compute backoff delay
                delay = 2 ** retries_done
                retries_done += 1
                delays = self.delays.get(job_id, [])
                delays.append(delay)
                self.delays[job_id] = delays
                self.retry_counts[job_id] = retries_done
                # Continue to next attempt without sleeping