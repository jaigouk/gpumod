from typing import Callable

class JobQueue:
    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs[job_id]
        self.retry_counts = getattr(self, "retry_counts", {})
        self.recorded_delays = getattr(self, "recorded_delays", [])
        backoff_delays = (1, 2, 4)

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt == 3:
                    return False
                delay = backoff_delays[attempt]
                self.retry_counts[job_id] = self.retry_counts.get(job_id, 0) + 1
                self.recorded_delays.append({
                    "job_id": job_id,
                    "attempt": attempt + 1,
                    "delay_seconds": delay,
                })

        return False