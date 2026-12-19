from typing import Any, Callable, Dict, List, Optional


class Job:
    """A queued job together with its retry bookkeeping."""

    __slots__ = ("job_id", "data", "attempts", "retry_count",
                 "delays", "last_error", "status")

    def __init__(self, job_id: str, data: Dict[str, Any]):
        self.job_id = job_id
        self.data = data
        self.attempts = 0
        self.retry_count = 0
        self.delays: List[float] = []
        self.last_error: Optional[BaseException] = None
        self.status: str = "pending"


class JobQueue:
    MAX_ATTEMPTS = 4
    BACKOFF_SCHEDULE = (1.0, 2.0, 4.0)  # seconds: 1s, 2s, 4s

    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []

    # --- existing API -------------------------------------------------

    def add_job(self, job_id: str, data: dict) -> None:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = Job(job_id, dict(data))
        self._order.append(job_id)

    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(job_id) from None

    def job_ids(self) -> List[str]:
        return list(self._order)

    # --- retry / processing -------------------------------------------

    def retry_count(self, job_id: str) -> int:
        return self.get_job(job_id).retry_count

    def backoff_delays(self, job_id: str) -> List[float]:
        return list(self.get_job(job_id).delays)

    def retry(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Re-run a job through the retrying processor."""
        return self.process_job(job_id, processor)

    def process_job(self, job_id: str, processor: Callable[[dict], Any]) -> bool:
        """Attempt the job up to MAX_ATTEMPTS times with exponential backoff.

        Never actually sleeps: the delays are recorded on the job as data.
        Returns True on the first successful attempt, False if every attempt
        raises.
        """
        job = self.get_job(job_id)

        job.attempts = 0
        job.retry_count = 0
        job.delays = []
        job.last_error = None
        job.status = "pending"

        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            job.attempts = attempt
            try:
                processor(job.data)
            except Exception as exc:
                job.last_error = exc
                if attempt >= self.MAX_ATTEMPTS:
                    break
                # delay for this retry: 1s, then 2s, then 4s
                delay = self.BACKOFF_SCHEDULE[attempt - 1]
                job.delays.append(delay)
                job.retry_count += 1
                # recorded only -- no time.sleep() here
                continue
            job.status = "succeeded"
            return True

        job.status = "failed"
        return False